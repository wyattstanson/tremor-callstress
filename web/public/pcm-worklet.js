/* Microphone tap for the live view.
 *
 * An AudioWorkletProcessor, not a ScriptProcessorNode: ScriptProcessorNode is
 * deprecated and runs on the main thread, so a React render lands as a gap in
 * the recording. This runs on the audio thread, where a dropped frame is the
 * only thing that can go wrong and nothing else can cause it.
 *
 * It does no work beyond copying. Resampling, scaling and framing all happen
 * on the main thread in lib/mic.ts, where they can be unit-tested; anything
 * clever in here would be untestable and would run 375 times a second.
 */
class PcmTap extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    // No input yet, or the track ended. Returning true keeps the node alive
    // so recording survives a device switch.
    if (!channel || channel.length === 0) return true;
    // Copy: the render quantum's buffer is reused by the engine on the next
    // call, so posting it directly would deliver whatever is in it by the
    // time the main thread reads it.
    this.port.postMessage(new Float32Array(channel));
    return true;
  }
}

registerProcessor("pcm-tap", PcmTap);
