// The frame ID belongs to this connection. The source frame can repeat when a clip loops.
export function readFrame(packet) {
  const data = new Uint8Array(packet);
  const newline = data.subarray(0, 4096).indexOf(10);
  if (newline < 0 || newline === data.length - 1) throw new Error('Invalid frame packet.');
  const header = JSON.parse(new TextDecoder().decode(data.subarray(0, newline)));
  if (!Number.isSafeInteger(header?.frame) || header.frame < 0) throw new Error('Invalid frame ID.');
  return { head: header, jpeg: data.subarray(newline + 1) };
}

// Canvas uses object-fit: contain. Only clicks inside the displayed picture reach ICF.
export function imagePoint(rect, width, height, clientX, clientY) {
  if (width <= 0 || height <= 0 || rect.width <= 0 || rect.height <= 0) return null;
  const scale = Math.min(rect.width / width, rect.height / height);
  const pictureWidth = width * scale;
  const pictureHeight = height * scale;
  const x = (clientX - rect.left - (rect.width - pictureWidth) / 2) / pictureWidth;
  const y = (clientY - rect.top - (rect.height - pictureHeight) / 2) / pictureHeight;
  if (x >= 0 && x < 1 && y >= 0 && y < 1) return { x, y };
  return null;
}
