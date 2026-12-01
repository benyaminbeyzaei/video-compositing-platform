const WINDOW_MS = 1000;
const CLOCK_SAMPLES = 8;

function elapsed(start, end) {
  if (!Number.isFinite(start) || !Number.isFinite(end)) return null;
  const ms = end - start;
  return Number.isFinite(ms) && ms >= 0 ? ms : null;
}

function rate(count, ms) {
  if (!Number.isFinite(count) || count < 0 || !(ms > 0)) return null;
  const value = count * 1000 / ms;
  return Number.isFinite(value) ? value : null;
}

// Browser times use an epoch clock so that the same samples can align worker timestamps.
export function createStreamMetrics() {
  const samples = [];
  const clock = [];
  let offset = null, rtt = null;

  function reset() {
    samples.length = 0;
  }

  function notePong(browserSentMs, workerMs, browserReceivedMs) {
    const roundTrip = elapsed(browserSentMs, browserReceivedMs);
    if (roundTrip === null || !Number.isFinite(workerMs)) return;
    const difference = browserSentMs + roundTrip / 2 - workerMs;
    if (!Number.isFinite(difference)) return;
    clock.push({ rtt: roundTrip, offset: difference });
    if (clock.length > CLOCK_SAMPLES) clock.shift();
    // A delayed ping can skew the midpoint. Prefer the fastest recent round trip.
    offset = clock.reduce((best, sample) => sample.rtt <= best.rtt ? sample : best).offset;
    rtt = roundTrip;
  }

  function receive(head, bytes, receivedMs) {
    if (!Number.isFinite(receivedMs)) return;
    const previous = samples.at(-1);
    if (previous && receivedMs < previous.received) reset();
    samples.push({ received: receivedMs, bytes, rendered: head?.rendered, produced: head?.produced });
    while (samples[0].received < receivedMs - WINDOW_MS) samples.shift();
  }

  function throughput() {
    const first = samples[0], last = samples.at(-1);
    if (samples.length < 2) return { renderedFps: null, receivedFps: null, mbps: null };
    const span = elapsed(first.received, last.received);
    const produced = Number.isSafeInteger(first.produced) && first.produced >= 0 && Number.isSafeInteger(last.produced)
      ? last.produced - first.produced : null;
    const payloads = samples.slice(1); // The first receipt anchors the interval before any bytes are counted.
    const bytes = payloads.every(sample => Number.isFinite(sample.bytes) && sample.bytes >= 0)
      ? payloads.reduce((total, sample) => total + sample.bytes, 0) : null;
    const byteRate = rate(bytes, span);
    return {
      renderedFps: rate(produced, elapsed(first.rendered, last.rendered)),
      receivedFps: rate(samples.length - 1, span),
      mbps: byteRate === null ? null : byteRate / 125000,
    };
  }

  function acrossClocks(workerMs, browserMs) {
    if (offset === null || !Number.isFinite(workerMs) || !Number.isFinite(browserMs)) return null;
    const ms = browserMs - (workerMs + offset);
    // These intervals are estimates because the time split within each ping is unknown.
    return Number.isFinite(ms) ? Math.max(0, ms) : null;
  }

  function paint(head, receivedMs, paintedMs) {
    const { captured, decoded, started, finished, rendered, sent } = head ?? {};
    const toSend = elapsed(captured, sent);
    const relay = acrossClocks(sent, receivedMs);
    const browser = elapsed(receivedMs, paintedMs);
    return {
      delay: {
        total: [toSend, relay, browser].every(Number.isFinite) ? toSend + relay + browser : null,
        worker: elapsed(captured, rendered) ?? elapsed(captured, finished),
        decode: elapsed(captured, decoded),
        queue: elapsed(decoded, started),
        render: elapsed(started, finished),
        encode: elapsed(Number.isFinite(finished) ? finished : rendered, sent),
        relay,
        browser,
      },
      throughput: throughput(),
      rtt,
    };
  }

  return { reset, notePong, receive, paint };
}
