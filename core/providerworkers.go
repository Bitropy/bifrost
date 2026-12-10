package bifrost

import (
	"sync"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
)

// providerWorkerIdleTimeout is how long an on-demand provider worker waits for
// a request before it exits. Starting a worker costs a few microseconds, so the
// value only trades how fast an idle provider returns its goroutines against how
// often a bursty provider restarts them.
var providerWorkerIdleTimeout = 10 * time.Second

// startProviderWorkers configures pq so that workers start when requests are
// queued, up to Concurrency, and exit after providerWorkerIdleTimeout without
// work. An unbuffered queue starts all workers up front and never retires them:
// a send on it only completes when a worker is already receiving, so no producer
// could ever trigger a start. The check reads the queue, not the config: a
// provider constructor may raise BufferSize after the queue was built from the
// original value.
func (bifrost *Bifrost) startProviderWorkers(provider schemas.Provider, config *schemas.ProviderConfig, pq *ProviderQueue, wg *sync.WaitGroup) {
	eager := cap(pq.queue) == 0
	idleTimeout := providerWorkerIdleTimeout
	if eager {
		idleTimeout = 0
	}
	pq.configureWorkers(config.ConcurrencyAndBufferSize.Concurrency, idleTimeout, eager, func() {
		wg.Add(1)
		go bifrost.requestWorker(provider, config, pq, wg)
	})
}

// configureWorkers sets up pq's workers; prestart starts all maxWorkers of them
// now. pq is already published, so a producer may have queued a request whose
// wake found no configuration: start workers for it here.
func (pq *ProviderQueue) configureWorkers(maxWorkers int, idleTimeout time.Duration, prestart bool, startWorker func()) {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	pq.maxWorkers = maxWorkers
	pq.idleTimeout = idleTimeout
	pq.startWorker = startWorker
	for prestart && pq.workers < pq.maxWorkers && !pq.isClosing() {
		pq.startWorkerLocked()
	}
	pq.startWorkersLocked()
}

// wake starts workers until every queued request has an idle worker or the
// queue runs Concurrency workers. Whoever puts a request on the queue calls it
// after the send. It reports whether the queue is closing: the send may then have
// landed after the closing drain, with no worker left to take it, so the caller
// drains the queue itself.
func (pq *ProviderQueue) wake() (closing bool) {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	pq.startWorkersLocked()
	return pq.isClosing()
}

// wakeQueue runs after a producer's send. On a closing queue the send may have
// landed after the closing drain, with no worker left to take it, so the
// producer drains the queue itself.
func (bifrost *Bifrost) wakeQueue(pq *ProviderQueue) {
	if pq.wake() {
		bifrost.drainQueueWithErrors(pq)
	}
}

// startWorkersLocked never starts a worker once the queue is closing, so a
// WaitGroup.Add never races the Wait that follows signalClosing.
func (pq *ProviderQueue) startWorkersLocked() {
	for pq.idle < len(pq.queue) && pq.workers < pq.maxWorkers && !pq.isClosing() {
		pq.startWorkerLocked()
	}
}

func (pq *ProviderQueue) startWorkerLocked() {
	pq.workers++
	pq.idle++ // counted idle from the start, so the next wake does not start another for the same request
	pq.startWorker()
}

// workerBusy is called by a worker that took a request. A producer that counted
// this worker as idle did not start one for its own request, so the check runs again.
func (pq *ProviderQueue) workerBusy() {
	pq.mu.Lock()
	pq.idle--
	pq.startWorkersLocked()
	pq.mu.Unlock()
}

// workerIdle is called by a worker that finished a request and waits for the next.
func (pq *ProviderQueue) workerIdle() {
	pq.mu.Lock()
	pq.idle++
	pq.mu.Unlock()
}

// retireIdleWorker reports whether a worker whose idle timer fired may exit,
// and removes it from the counts if so. It refuses while a request is queued:
// that request's producer may have counted this worker as idle and started none.
func (pq *ProviderQueue) retireIdleWorker() bool {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	if len(pq.queue) > 0 {
		return false
	}
	pq.workers--
	pq.idle--
	return true
}

// saturated reports whether the queue already runs its maximum number of
// workers, or has none configured yet. DropExcessRequests drops a request only
// then: while it is below the maximum, idle workers have been started for every
// queued request.
func (pq *ProviderQueue) saturated() bool {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	return pq.workers >= pq.maxWorkers
}

// providerWorker is one worker's side of the pool: its idle timer and whether it
// holds a request.
type providerWorker struct {
	pq    *ProviderQueue
	timer *time.Timer // nil when the worker never exits for being idle
	busy  bool
}

func (pq *ProviderQueue) newWorker() providerWorker {
	w := providerWorker{pq: pq}
	if pq.idleTimeout > 0 {
		w.timer = time.NewTimer(pq.idleTimeout)
	}
	return w
}

func (w *providerWorker) stop() {
	if w.timer != nil {
		w.timer.Stop()
	}
}

// next returns the worker's next request, or nil when the worker must exit: the
// queue is closing, after buffered requests got an error, or the worker has been
// idle for idleTimeout with nothing queued. It moves the worker between idle and
// busy in the pool's counts and ends the request's queue wait.
func (w *providerWorker) next(bifrost *Bifrost) *ChannelMessage {
	if w.busy {
		w.pq.workerIdle()
		w.busy = false
	}
	req := w.wait(bifrost)
	if req == nil {
		return nil
	}
	bifrost.endQueueWaitSpan(req)
	schemas.RecordQueueWait(req.Context, time.Since(req.enqueuedAt))
	w.pq.workerBusy()
	w.busy = true
	return req
}

func (w *providerWorker) wait(bifrost *Bifrost) *ChannelMessage {
	pq := w.pq
	var idle <-chan time.Time
	if w.timer != nil {
		w.timer.Reset(pq.idleTimeout)
		idle = w.timer.C
	}
	for {
		select {
		case r := <-pq.queue:
			return r
		case <-pq.done:
			// Answer buffered requests so their callers are not left waiting.
			bifrost.drainQueueWithErrors(pq)
			return nil
		case <-idle:
			if pq.retireIdleWorker() {
				return nil
			}
			w.timer.Reset(pq.idleTimeout)
		}
	}
}
