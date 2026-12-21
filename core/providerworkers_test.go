package bifrost

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
)

// setWorkerIdleTimeout shortens the idle timeout for one test. Tests that call it
// must not run in parallel with tests that build providers.
func setWorkerIdleTimeout(t *testing.T, d time.Duration) {
	t.Helper()
	prev := providerWorkerIdleTimeout
	providerWorkerIdleTimeout = d
	t.Cleanup(func() { providerWorkerIdleTimeout = prev })
}

// gatedUpstream answers chat completions after release is closed and records the
// highest number of requests it held at once.
type gatedUpstream struct {
	release  chan struct{}
	inFlight atomic.Int32
	peak     atomic.Int32
	arrived  chan struct{}
}

func newGatedUpstream(t *testing.T) (*gatedUpstream, *httptest.Server) {
	t.Helper()
	g := &gatedUpstream{release: make(chan struct{}), arrived: make(chan struct{}, 1024)}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := g.inFlight.Add(1)
		for {
			p := g.peak.Load()
			if n <= p || g.peak.CompareAndSwap(p, n) {
				break
			}
		}
		g.arrived <- struct{}{}
		select {
		case <-g.release:
		case <-r.Context().Done():
		}
		g.inFlight.Add(-1)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, chatCompletionBody)
	}))
	t.Cleanup(server.Close)
	return g, server
}

func newWorkerTestClient(t *testing.T, baseURL string, concurrency, buffer int, configure func(*MockAccount)) *Bifrost {
	t.Helper()
	account := mockAccountFor(baseURL)
	account.UpdateProviderConfig(schemas.OpenAI, concurrency, buffer)
	account.configs[schemas.OpenAI].NetworkConfig.MaxRetries = 0
	if configure != nil {
		configure(account)
	}
	client, err := Init(context.Background(), schemas.BifrostConfig{
		Account: account,
		Logger:  NewDefaultLogger(schemas.LogLevelError),
	})
	if err != nil {
		t.Fatalf("Init failed: %v", err)
	}
	t.Cleanup(client.Shutdown)
	return client
}

func providerQueue(t *testing.T, client *Bifrost, key schemas.ModelProvider) *ProviderQueue {
	t.Helper()
	v, ok := client.requestQueues.Load(key)
	if !ok {
		t.Fatalf("no queue for %s", key)
	}
	return v.(*ProviderQueue)
}

func (pq *ProviderQueue) workerCounts() (workers, idle int) {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	return pq.workers, pq.idle
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func recvWithin[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(10 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		var zero T
		return zero
	}
}

func sendChat(client *Bifrost) *schemas.BifrostError {
	ctx := schemas.NewBifrostContext(context.Background(), time.Now().Add(30*time.Second))
	defer ctx.Cancel()
	_, err := client.ChatCompletionRequest(ctx, chatRequest())
	return err
}

// The pool starts no worker until a request is queued, runs one worker per
// concurrent request up to Concurrency, and returns to zero once idle.
func TestProviderWorkers_StartOnDemandUpToConcurrencyAndRetire(t *testing.T) {
	tests := []struct {
		name        string
		concurrency int
		requests    int
		wantPeak    int32
	}{
		{name: "one request", concurrency: 8, requests: 1, wantPeak: 1},
		{name: "below the limit", concurrency: 8, requests: 5, wantPeak: 5},
		{name: "at the limit", concurrency: 4, requests: 4, wantPeak: 4},
		{name: "above the limit queues the rest", concurrency: 3, requests: 9, wantPeak: 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setWorkerIdleTimeout(t, 20*time.Millisecond)
			up, server := newGatedUpstream(t)
			client := newWorkerTestClient(t, server.URL, tt.concurrency, 100, nil)
			pq := providerQueue(t, client, schemas.OpenAI)
			if w, _ := pq.workerCounts(); w != 0 {
				t.Fatalf("workers after Init = %d, want 0", w)
			}

			var wg sync.WaitGroup
			var failed atomic.Int32
			for range tt.requests {
				wg.Go(func() {
					if err := sendChat(client); err != nil {
						failed.Add(1)
					}
				})
			}
			for range tt.wantPeak {
				<-up.arrived
			}
			if w, _ := pq.workerCounts(); w != int(tt.wantPeak) {
				t.Errorf("workers while busy = %d, want %d", w, tt.wantPeak)
			}
			close(up.release)
			wg.Wait()
			if failed.Load() != 0 {
				t.Fatalf("%d requests failed", failed.Load())
			}
			if got := up.peak.Load(); got != tt.wantPeak {
				t.Errorf("peak concurrent upstream calls = %d, want %d", got, tt.wantPeak)
			}
			waitFor(t, "idle workers to retire", func() bool {
				w, i := pq.workerCounts()
				return w == 0 && i == 0
			})
		})
	}
}

// The interleavings of a producer and the last worker. Each step runs the real
// ProviderQueue method; startWorker only counts, so the test controls every step.
func TestProviderWorkers_NoLostWakeup(t *testing.T) {
	type step int
	const (
		enqueue  step = iota // a producer's send onto the queue
		wake                 // the producer's wake after its send
		receive              // a worker takes a request off the queue
		busy                 // that worker's workerBusy
		retire               // an idle worker's timer fires: retireIdleWorker
		retireOK             // as retire, and the worker must be allowed to exit
		retireNo             // as retire, and the worker must be kept
	)
	tests := []struct {
		name       string
		workers    int
		idle       int
		max        int
		steps      []step
		wantStarts int
	}{
		{name: "last worker exits, then the request is enqueued", workers: 1, idle: 1, max: 4,
			steps: []step{retireOK, enqueue, wake}, wantStarts: 1},
		{name: "request enqueued while the last worker decides to exit", workers: 1, idle: 1, max: 4,
			steps: []step{enqueue, retireNo, wake}, wantStarts: 0},
		{name: "request enqueued, woken, then the last worker's timer fires", workers: 1, idle: 1, max: 4,
			steps: []step{enqueue, wake, retireNo}, wantStarts: 0},
		{name: "producer counts a worker that just took another request", workers: 1, idle: 1, max: 4,
			steps: []step{enqueue, receive, enqueue, wake, busy}, wantStarts: 1},
		{name: "worker marks itself busy before the producer wakes", workers: 1, idle: 1, max: 4,
			steps: []step{enqueue, receive, busy, enqueue, wake}, wantStarts: 1},
		{name: "a burst starts one worker per request", workers: 0, idle: 0, max: 4,
			steps: []step{enqueue, enqueue, enqueue, wake, wake, wake}, wantStarts: 3},
		{name: "a burst stops at the limit", workers: 0, idle: 0, max: 2,
			steps: []step{enqueue, enqueue, enqueue, wake, wake, wake}, wantStarts: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			starts := 0
			pq := &ProviderQueue{
				queue:      make(chan *ChannelMessage, 8),
				done:       make(chan struct{}),
				maxWorkers: tt.max,
				workers:    tt.workers,
				idle:       tt.idle,
			}
			pq.startWorker = func() { starts++ }
			for i, s := range tt.steps {
				switch s {
				case enqueue:
					pq.queue <- &ChannelMessage{}
				case wake:
					(&Bifrost{}).wakeQueue(pq)
				case receive:
					<-pq.queue
				case busy:
					pq.workerBusy()
				case retireOK, retireNo:
					if got := pq.retireIdleWorker(); got != (s == retireOK) {
						t.Fatalf("step %d: retireIdleWorker = %v, want %v", i, got, s == retireOK)
					}
				}
			}
			if starts != tt.wantStarts {
				t.Errorf("started %d workers, want %d", starts, tt.wantStarts)
			}
			// Every queued request has an idle worker that will take it, unless the pool is full.
			if w, i := pq.workerCounts(); len(pq.queue) > i && w < pq.maxWorkers {
				t.Errorf("%d queued requests, %d idle workers, %d/%d workers: a request is stranded", len(pq.queue), i, w, pq.maxWorkers)
			}
		})
	}
}

// UpdateProvider and prepareProvider publish a queue before configuring its
// workers, so a rerouted producer can enqueue and wake first. Configuring must
// start a worker for that request.
func TestProviderWorkers_RequestQueuedBeforeConfigure(t *testing.T) {
	starts := 0
	pq := &ProviderQueue{queue: make(chan *ChannelMessage, 4), done: make(chan struct{})}
	pq.queue <- &ChannelMessage{}
	(&Bifrost{}).wakeQueue(pq)
	pq.configureWorkers(4, func() { starts++ })
	if w, i := pq.workerCounts(); starts != 1 || w != 1 || i != 1 {
		t.Fatalf("started %d, workers %d, idle %d; want 1 worker for the queued request", starts, w, i)
	}
}

// A zero BufferSize gets the default before the queue is built, at Init and on
// UpdateProvider, so the queue is never unbuffered: no send on one could complete,
// because workers only start after a send.
func TestProviderWorkers_ZeroBufferSizeGetsDefaultQueue(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, chatCompletionBody)
	}))
	t.Cleanup(server.Close)
	var account *MockAccount
	client := newWorkerTestClient(t, server.URL, 2, 0, func(a *MockAccount) { account = a })
	steps := []struct {
		name   string
		update bool
	}{{"init", false}, {"update provider", true}}
	for _, step := range steps {
		if step.update {
			account.UpdateProviderConfig(schemas.OpenAI, 2, 0)
			if err := client.UpdateProvider(schemas.OpenAI); err != nil {
				t.Fatalf("UpdateProvider: %v", err)
			}
		}
		if got := cap(providerQueue(t, client, schemas.OpenAI).queue); got != schemas.DefaultBufferSize {
			t.Fatalf("%s: queue capacity %d, want %d", step.name, got, schemas.DefaultBufferSize)
		}
		if err := sendChat(client); err != nil {
			t.Fatalf("%s: request failed: %+v", step.name, err.Error)
		}
	}
}

// A send that lands on a closing queue after its last drain gets the shutdown
// error from its own producer instead of waiting for its deadline. No worker
// starts, so no WaitGroup.Add can follow the Wait that RemoveProvider,
// UpdateProvider and Shutdown run after signalClosing.
func TestProviderWorkers_ProducerDrainsClosingQueue(t *testing.T) {
	b := &Bifrost{}
	pq := &ProviderQueue{queue: make(chan *ChannelMessage, 4), done: make(chan struct{}), maxWorkers: 4}
	pq.startWorker = func() { t.Fatal("a worker started on a closing queue") }
	pq.signalClosing()
	msg := &ChannelMessage{Err: make(chan schemas.BifrostError, 1)}
	pq.queue <- msg
	b.wakeQueue(pq)
	select {
	case err := <-msg.Err:
		if err.Error == nil || err.Error.Message != "provider is shutting down" {
			t.Fatalf("got %+v, want the shutdown error", err.Error)
		}
	default:
		t.Fatal("the queued request got no error: it would wait for its deadline")
	}
}

// Workers retire after every request while producers keep arriving, so enqueues
// race the exit of the last worker all the time. Every request must be served.
func TestProviderWorkers_StressEnqueueRacesRetire(t *testing.T) {
	setWorkerIdleTimeout(t, time.Microsecond)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, chatCompletionBody)
	}))
	t.Cleanup(server.Close)
	client := newWorkerTestClient(t, server.URL, 4, 8, nil)
	pq := providerQueue(t, client, schemas.OpenAI)

	const producers, perProducer = 16, 60
	var wg sync.WaitGroup
	var failed atomic.Int32
	for p := range producers {
		wg.Go(func() {
			for i := range perProducer {
				if (p+i)%3 == 0 {
					runtime.Gosched()
				}
				if err := sendChat(client); err != nil {
					failed.Add(1)
				}
			}
		})
	}
	wg.Wait()
	if failed.Load() != 0 {
		t.Fatalf("%d of %d requests failed", failed.Load(), producers*perProducer)
	}
	waitFor(t, "workers to retire", func() bool {
		w, _ := pq.workerCounts()
		return w == 0
	})
}

// DropExcessRequests drops a request only when Concurrency workers run and the
// buffer is full, as with a pool that started all its workers up front.
func TestProviderWorkers_DropExcessRequests(t *testing.T) {
	up, server := newGatedUpstream(t)
	client := newWorkerTestClient(t, server.URL, 2, 1, nil)
	client.UpdateDropExcessRequests(true)

	// Two requests below the limit are served even though the one-slot buffer
	// fills before the second worker starts.
	results := make(chan *schemas.BifrostError, 4)
	for range 2 {
		go func() { results <- sendChat(client) }()
	}
	recvWithin(t, up.arrived, "the first request upstream")
	recvWithin(t, up.arrived, "the second request upstream")

	// Both workers are busy: the third waits in the buffer, the fourth is dropped.
	go func() { results <- sendChat(client) }()
	waitFor(t, "the third request to be queued", func() bool {
		return len(providerQueue(t, client, schemas.OpenAI).queue) == 1
	})
	if err := sendChat(client); err == nil || err.Error == nil {
		t.Fatal("fourth request was not dropped")
	}
	close(up.release)
	for range 3 {
		if err := recvWithin(t, results, "a queued request's result"); err != nil {
			t.Fatalf("a request within the limit failed: %s", err.Error.Message)
		}
	}
}

// With DropExcessRequests, a producer that finds the buffer full below
// Concurrency wakes the queue itself and drops once the pool is full, instead of
// blocking until a busy worker frees a slot. Here the producer that filled the
// buffer never woke it, and the worker that wake starts never receives.
func TestProviderWorkers_SendOrDropNeverBlocksOnFullBuffer(t *testing.T) {
	b := &Bifrost{logger: NewNoOpLogger()}
	pq := &ProviderQueue{queue: make(chan *ChannelMessage, 1), done: make(chan struct{}), maxWorkers: 2, workers: 1}
	pq.startWorker = func() {}
	pq.queue <- &ChannelMessage{}
	ctx := schemas.NewBifrostContext(context.Background(), time.Now().Add(5*time.Second))
	t.Cleanup(ctx.Cancel)
	err := b.sendOrDrop(ctx, pq, &ChannelMessage{})
	if err == nil || err.Error == nil || err.Error.Message != newBifrostQueueFullError().Error.Message {
		t.Fatalf("got %+v, want the queue-full drop", err)
	}
	if w, _ := pq.workerCounts(); w != 2 {
		t.Fatalf("workers %d, want 2: the producer must start the worker before it drops", w)
	}
}

// UpdateProvider under load: requests sent across repeated updates are served by
// on-demand workers of whichever queue they land on, and old workers exit. A
// producer still holding the old queue can lose the race to its done channel and
// get "provider is shutting down"; the eager pool does the same, so only other
// failures, which would mean a stranded or mishandled request, count.
func TestProviderWorkers_UpdateProviderUnderLoad(t *testing.T) {
	setWorkerIdleTimeout(t, time.Millisecond)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, chatCompletionBody)
	}))
	t.Cleanup(server.Close)
	client := newWorkerTestClient(t, server.URL, 4, 64, nil)

	stop := make(chan struct{})
	var wg sync.WaitGroup
	var failed, served, shuttingDown atomic.Int32
	for range 8 {
		wg.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				switch err := sendChat(client); {
				case err == nil:
					served.Add(1)
				case err.Error != nil && err.Error.Message == "provider is shutting down":
					shuttingDown.Add(1)
				default:
					failed.Add(1)
				}
			}
		})
	}
	for range 20 {
		if err := client.UpdateProvider(schemas.OpenAI); err != nil {
			t.Fatalf("UpdateProvider: %v", err)
		}
		time.Sleep(5 * time.Millisecond)
	}
	close(stop)
	wg.Wait()
	if failed.Load() != 0 {
		t.Fatalf("%d requests failed across updates (%d served)", failed.Load(), served.Load())
	}
	t.Logf("served %d, refused while the old queue closed %d", served.Load(), shuttingDown.Load())
	pq := providerQueue(t, client, schemas.OpenAI)
	waitFor(t, "workers to retire", func() bool {
		w, _ := pq.workerCounts()
		return w == 0
	})
}

// RemoveProvider still waits for a request a worker holds, and that request completes.
func TestProviderWorkers_RemoveProviderWaitsForInFlight(t *testing.T) {
	up, server := newGatedUpstream(t)
	client := newWorkerTestClient(t, server.URL, 4, 8, nil)
	result := make(chan *schemas.BifrostError, 1)
	go func() { result <- sendChat(client) }()
	<-up.arrived

	removed := make(chan error, 1)
	go func() { removed <- client.RemoveProvider(schemas.OpenAI) }()
	select {
	case err := <-removed:
		t.Fatalf("RemoveProvider returned (%v) while a request was in flight", err)
	case <-time.After(50 * time.Millisecond):
	}
	close(up.release)
	if err := <-result; err != nil {
		t.Fatalf("in-flight request failed: %s", err.Error.Message)
	}
	if err := <-removed; err != nil {
		t.Fatalf("RemoveProvider: %v", err)
	}
}

// An idle provider holds no worker goroutines, however high Concurrency is.
func TestProviderWorkers_IdleProvidersHoldNoGoroutines(t *testing.T) {
	const providers, concurrency = 5, 128
	before := runtime.NumGoroutine()
	client := newWorkerTestClient(t, "http://127.0.0.1:1", concurrency, 512, func(a *MockAccount) {
		for i := range providers - 1 {
			key := schemas.ModelProvider(fmt.Sprintf("idle-%d", i))
			a.AddProviderWithBaseURL(key, concurrency, 512, "http://127.0.0.1:1")
			a.SetCustomProviderConfig(key, &schemas.CustomProviderConfig{CustomProviderKey: string(key), BaseProviderType: schemas.OpenAI})
		}
	})
	if delta := runtime.NumGoroutine() - before; delta >= concurrency {
		t.Fatalf("Init of %d idle providers added %d goroutines, want fewer than one provider's Concurrency (%d)", providers, delta, concurrency)
	}
	client.requestQueues.Range(func(key, value any) bool {
		if w, _ := value.(*ProviderQueue).workerCounts(); w != 0 {
			t.Errorf("provider %v runs %d workers while idle", key, w)
		}
		return true
	})
}

// BenchmarkProviderWorkersUnary measures end-to-end unary throughput through one
// provider with Concurrency 128 against an in-process upstream, and reports the
// goroutines an idle provider holds after Init.
func BenchmarkProviderWorkersUnary(b *testing.B) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, chatCompletionBody)
	}))
	defer server.Close()
	before := runtime.NumGoroutine()
	account := mockAccountFor(server.URL)
	account.UpdateProviderConfig(schemas.OpenAI, 128, 512)
	account.configs[schemas.OpenAI].NetworkConfig.MaxRetries = 0
	client, err := Init(context.Background(), schemas.BifrostConfig{Account: account, Logger: NewDefaultLogger(schemas.LogLevelError)})
	if err != nil {
		b.Fatalf("Init failed: %v", err)
	}
	defer client.Shutdown()
	idle := runtime.NumGoroutine() - before
	b.SetParallelism(16)
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if err := sendChat(client); err != nil {
				b.Errorf("request failed: %s", err.Error.Message)
				return
			}
		}
	})
	b.ReportMetric(float64(idle), "idle-goroutines")
}
