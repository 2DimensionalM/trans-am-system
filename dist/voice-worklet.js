class VedaPcmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.targetRate = opts.targetSampleRate || 16000;
    this.chunkSamples = opts.chunkSamples || 3200; // 200 ms at 16 kHz
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.active = true;
    this.output = new Int16Array(this.chunkSamples);
    this.offset = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg && msg.type === "flush") {
        this.active = false;
        this.emitBuffer(true);
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  emitBuffer(force = false) {
    if (this.offset === 0) return;
    if (!force && this.offset < this.chunkSamples) return;
    const chunk = this.offset === this.chunkSamples
      ? this.output
      : this.output.slice(0, this.offset);
    this.port.postMessage({ type: "pcm", buffer: chunk.buffer }, [chunk.buffer]);
    this.output = new Int16Array(this.chunkSamples);
    this.offset = 0;
  }

  pushSample(value) {
    const clamped = value < -1 ? -1 : value > 1 ? 1 : value;
    this.output[this.offset++] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    if (this.offset >= this.chunkSamples) {
      this.emitBuffer(false);
    }
  }

  process(inputs) {
    if (!this.active) return false;
    const channel = inputs[0]?.[0];
    if (!channel || channel.length === 0) return true;

    if (Math.abs(this.ratio - 1) < 1e-4) {
      for (let i = 0; i < channel.length; i++) {
        this.pushSample(channel[i]);
      }
      return true;
    }

    // Box-averaged / linearly interpolated downsampling to 16 kHz.
    const ratio = this.ratio;
    let pos = this.phase;
    while (pos < channel.length) {
      const start = Math.floor(pos);
      const next = pos + ratio;
      const end = Math.min(channel.length, Math.ceil(next));
      if (ratio >= 1.5 && end > start + 1) {
        let sum = 0;
        let count = 0;
        for (let i = start; i < end; i++) {
          sum += channel[i];
          count++;
        }
        this.pushSample(sum / count);
      } else {
        const idx = start;
        const frac = pos - idx;
        const a = channel[idx];
        const b = idx + 1 < channel.length ? channel[idx + 1] : a;
        this.pushSample(a + (b - a) * frac);
      }
      pos = next;
    }
    this.phase = pos - channel.length;
    return true;
  }
}

registerProcessor("veda-pcm-processor", VedaPcmProcessor);
