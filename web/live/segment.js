// Live cut-out method: a segmentation model in the browser. Not built yet; it has the interface of web/live/chroma.js
// (web/README.md, Live object) so the page can name it with &method=segment.
export const DEFAULTS = {};

export function create(gl, video, settings) {
  throw new Error('live method "segment" is not built yet: use &method=chroma (web/live/segment.js)');
}
