const FORMAT = 'video/webm;codecs=vp8';
const CHUNK_BYTES = 64 * 1024;
const BUFFER_BYTES = 1024 * 1024;

export async function requestBrowserCamera() {
  const media = globalThis.navigator?.mediaDevices;
  const Recorder = globalThis.MediaRecorder;
  if (!media?.getUserMedia) throw new Error('Camera access requires a browser with camera support on localhost or HTTPS.');
  if (!Recorder?.isTypeSupported?.(FORMAT)) throw new Error('This browser cannot record a VP8 WebM camera stream. Try Chrome.');
  try {
    const stream = await media.getUserMedia({
      audio: false,
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
    });
    return { stream, Recorder };
  } catch (error) {
    const message = {
      NotAllowedError: 'Camera permission was denied. Allow camera access for this site.',
      SecurityError: 'Camera access is blocked by browser settings.',
      NotFoundError: 'No camera was found. Connect a camera before trying again.',
      NotReadableError: 'The camera could not start. Close other apps using it and try again.',
    }[error?.name];
    throw new Error(message ?? 'The camera could not start. Check the camera and try again.');
  }
}

export function stopCameraTracks(stream) {
  for (const track of stream.getTracks()) track.stop();
}

export function recordBrowserCamera({ stream, Recorder }, socket, isCurrent, fail) {
  const recorder = new Recorder(stream, { mimeType: FORMAT, videoBitsPerSecond: 2_500_000 });
  const send = ({ data }) => {
    if (!isCurrent() || !data.size) return;
    if (socket.readyState !== WebSocket.OPEN) return;
    // Keep whole WebM messages in order. A congested connection ends the camera session.
    if (socket.bufferedAmount + data.size > BUFFER_BYTES) {
      fail('The camera connection could not keep up.');
      return;
    }
    try {
      for (let offset = 0; offset < data.size; offset += CHUNK_BYTES) {
        socket.send(data.slice(offset, offset + CHUNK_BYTES));
      }
    } catch {
      fail('The camera stream could not be sent.');
    }
  };
  const stopped = () => { if (isCurrent()) fail('The browser stopped recording the camera.'); };
  recorder.addEventListener('dataavailable', send);
  recorder.addEventListener('error', stopped);
  recorder.addEventListener('stop', stopped);
  recorder.start(100);
  return () => {
    recorder.removeEventListener('dataavailable', send);
    recorder.removeEventListener('error', stopped);
    recorder.removeEventListener('stop', stopped);
    if (recorder.state !== 'inactive') recorder.stop();
  };
}
