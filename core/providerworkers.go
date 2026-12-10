package bifrost

import (
	"runtime"
	"sync"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
)

// providerWorkerIdleTimeout is how long an on-demand provider worker waits for
// a request before it exits. Starting a worker costs a few microseconds, so the
// value only trades how fast an idle provider returns its goroutines against how
// often a bursty provider restarts them.
var providerWorkerIdleTimeout = 10 * time.Second

// configureProviderWorkers configures pq so that workers start when requests are
// queued, up to Concurrency, and exit after providerWorkerIdleTimeout without
// work. It starts none itself unless a request is already queued.
func (bifrost *Bifrost) configureProviderWorkers(provider schemas.Provider, config *schemas.ProviderConfig, pq *ProviderQueue, wg *sync.WaitGroup) {
	pq.configureWorkers(config.ConcurrencyAndBufferSize.Concurrency, func() {
		wg.Add(1)
		go bifrost.requestWorker(provider, config, pq, wg)
	})
}

// configureWorkers sets up pq's workers. pq is already published, so a producer
// may have queued a request whose wakeQueue found no configuration: start workers for
// it here.
func (pq *ProviderQueue) configureWorkers(maxWorkers int, startWorker func()) {
	pq.mu.Lock()
	defer pq.mu.Unlock()
	pq.maxWorkers = maxWorkers
	pq.idleTimeout = providerWorkerIdleTimeout
	pq.startWorker = startWorker
	pq.startWorkersLocked()
}

// wakeQueue runs after every send onto pq. It starts workers until every queued
// request has an idle worker or the queue runs Concurrency workers. On a closing
// queue the send may have landed after the closing drain, with no worker left to
// take it, so the sender drains the queue itself.
func (bifrost *Bifrost) wakeQueue(pq *ProviderQueue) {
	pq.mu.Lock()
	pq.startWorkersLocked()
	closing := pq.isClosing()
	pq.mu.Unlock()
	if closing {
		bifrost.drainQueueWithErrors(pq)
	}
}

// sendOrDrop is the DropExcessRequests send, after a non-blocking send found the
// buffer full. It drops only once the queue runs Concurrency workers. Below
// that, the producer whose request filled the buffer may not have woken the
// queue yet, so this one wakes it and retries the send instead of blocking until
// a busy worker frees a slot.
func (bifrost *Bifrost) sendOrDrop(ctx *schemas.BifrostContext, pq *ProviderQueue, msg *ChannelMessage) *schemas.BifrostError {
	for {
		if pq.saturated() {
			bifrost.logger.Warn("request dropped: queue is full, please increase the queue size or set dropExcessRequests to false")
			return newBifrostQueueFullError()
		}
		if pq.isClosing() {
			return newBifrostErrorFromMsg("provider is shutting down")
		}
		bifrost.wakeQueue(pq)
		select {
		case pq.queue <- msg:
			return nil
		case <-pq.done:
			return newBifrostErrorFromMsg("provider is shutting down")
		case <-ctx.Done():
			return newBifrostCtxDoneError(ctx, "while waiting for queue space")
		default:
			// The woken workers have yet to take the queued requests.
			runtime.Gosched()
		}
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
	timer *time.Timer
	busy  bool
}

func (pq *ProviderQueue) newWorker() providerWorker {
	return providerWorker{pq: pq, timer: time.NewTimer(pq.idleTimeout)}
}

func (w *providerWorker) stop() {
	w.timer.Stop()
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
	w.timer.Reset(pq.idleTimeout)
	for {
		select {
		case r := <-pq.queue:
			return r
		case <-pq.done:
			// Answer buffered requests so their callers are not left waiting.
			bifrost.drainQueueWithErrors(pq)
			return nil
		case <-w.timer.C:
			if pq.retireIdleWorker() {
				return nil
			}
			w.timer.Reset(pq.idleTimeout)
		}
	}
}
