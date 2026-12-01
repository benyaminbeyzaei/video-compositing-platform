// A button that stands for a key looks pressed while that key is down, whichever way it is pressed: with the pointer on
// the button, or on the real keyboard (also while the picture's frame has the focus). The button names its key in
// data-hold (held: W A S D), data-press (one press: the light, the set-up) or data-key (anything else, such as Save).
// The look is the class "held" (app.css).
const buttons = code =>
  document.querySelectorAll(`[data-hold="${code}"], [data-press="${code}"], [data-key="${code}"]`);

export function showKey(code, on) {
  buttons(code).forEach(b => b.classList.toggle('held', on && !b.disabled));
}

export function releaseKeys() {
  document.querySelectorAll('button.held').forEach(b => b.classList.remove('held'));
}

// A button activated from the keyboard (Enter or Space on it) has no "down" and "up" of its own: it shows for a moment.
export function flashKey(code, ms = 150) {
  showKey(code, true);
  setTimeout(() => showKey(code, false), ms);
}

// The keys typed while the frame has the focus go to its page, not to this one: show those too. Only real key presses
// (isTrusted): the ones this page passes down to the frame are shown where they are passed. Call it when the frame has loaded.
export function watchFrame(frame, known) {
  let w;
  try {
    w = frame.contentWindow;
    w?.document;
  } catch {
    return;
  } // another origin: nothing to watch
  if (!w) return;
  for (const type of ['keydown', 'keyup'])
    w.addEventListener(type, e => {
      if (e.isTrusted && known(e.code) && !e.ctrlKey && !e.metaKey && !e.altKey) showKey(e.code, type === 'keydown');
    });
  w.addEventListener('blur', releaseKeys);
}
