const $ = id => document.getElementById(id);
let state = {}, ready = false, pending = false, frameURL = null;
let commands = Promise.resolve();
let audioEvent = null;
function updateAudio() {
  const feedback = state.audio;
  const player = $("knock-audio");
  if (!feedback) {
    if (audioEvent !== null) { player.pause(); player.removeAttribute("src"); player.load(); }
    audioEvent = null;
    player.hidden = true;
    $("audio-probabilities").replaceChildren();
    $("audio-clip").textContent = "";
    $("audio-status").textContent = "Knock a cup to hear a recording and see material probabilities.";
    return;
  }
  if (audioEvent === feedback.event_id) return;
  audioEvent = feedback.event_id;
  player.hidden = feedback.status !== "ok";
  if (feedback.status !== "ok") {
    $("audio-status").textContent = `Audio unavailable: ${feedback.message}`;
    return;
  }
  $("audio-status").textContent = `Audio prediction: ${feedback.label} (${(100 * feedback.confidence).toFixed(1)}%)`;
  $("audio-probabilities").replaceChildren(...Object.entries(feedback.probabilities).map(([material, probability]) => {
    const row = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = material;
    const bar = document.createElement("meter");
    bar.min = 0; bar.max = 1; bar.value = probability;
    bar.setAttribute("aria-label", material);
    const value = document.createElement("span");
    value.textContent = `${(probability * 100).toFixed(1)}%`;
    row.append(label, bar, value);
    return row;
  }));
  $("audio-clip").textContent = `Recording: ${feedback.clip_id}`;
  player.src = `/api/audio/${feedback.audio_id}`;
  player.play().catch(() => { /* Browsers may require pressing Play on the audio control. */ });
}
function send(data) {
  commands = commands.catch(() => {}).then(async () => {
    const response = await fetch('/api/command', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data), signal:AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error((await response.json()).error || 'Command failed');
    $('error').textContent = '';
  });
  commands.catch(error => { $('error').textContent = error.message; });
  return commands;
}
function updateControls() {
  $('cup').disabled = !ready || pending || !!state.skill;
  $('skills').disabled = !ready || pending || state.status === 'paused' || !!state.skill;
  for (const id of ['pause', 'reset', 'stop', 'camera']) $(id).disabled = !ready;
}
document.querySelectorAll('[data-skill]').forEach(button => {
  button.onclick = async () => {
    if ($('skills').disabled) return;
    pending = true;
    updateControls();
    try {
      await send({command:'skill', name:button.dataset.skill});
    } catch (_) { /* send displays the error */ }
    finally { pending = false; }
    // The next state poll re-enables controls after the server acknowledges ownership.
  };
});
$('cup').onchange = async () => {
  pending = true;
  updateControls();
  try { await send({command:'select_cup', cup_id:$('cup').value}); }
  catch (_) { /* send displays the error */ }
  finally { pending = false; }
};
$('stop').onclick = () => send({command:'stop'});
$('reset').onclick = () => send({command:'reset'});
$('pause').onclick = () => send({command:state.status === 'paused' ? 'resume' : 'pause'});
$('camera').onchange = () => send({command:'camera', camera:$('camera').value});
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !['BUTTON','SELECT','INPUT','TEXTAREA'].includes(event.target.tagName)) {
    event.preventDefault();
    if (ready && !event.repeat) send({command:'stop'});
  }
});
async function poll() {
  try {
    const response = await fetch('/api/state', {signal:AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error('Server unavailable');
    state = await response.json();
    ready = ['running','paused'].includes(state.status);
    if (state.cups) {
      const signature = JSON.stringify(state.cups);
      if ($('cup').dataset.catalog !== signature) {
        $('cup').replaceChildren(...state.cups.map(c => new Option(c.label, c.id)));
        $('cup').dataset.catalog = signature;
      }
      if (!pending && state.selected_cup) $('cup').value = state.selected_cup;
    }
    updateControls();
    updateAudio();
    $('status').textContent = state.status === 'running' ? '● Connected · running' : state.status;
    $('pause').textContent = state.status === 'paused' ? 'Resume' : 'Pause';
    if (state.status === 'error') $('error').textContent = state.message;
    $('loading').hidden = ready;
    if (!ready) $('loading').textContent = state.message || 'Connecting…';
    const result = state.skill_result;
    $('skill-status').textContent = state.skill
      ? `Running ${state.skill} · ${state.skill_steps} steps`
      : result ? `${result.name}: ${result.success ? 'Succeeded' : 'Failed / cancelled'} — ${result.message}`
      : state.status === 'paused' ? 'Paused. Resume to run a skill.' : 'Choose a skill to begin.';
    $('skill-result').hidden = !result;
    $('skill-result').textContent = result ? JSON.stringify(result, null, 2) : '';
    if (ready) {
      $('position').textContent = state.eef_position.map((n,i) => `${'XYZ'[i]} ${n.toFixed(3)}`).join('   ');
      $('gripper-state').textContent = state.gripper;
      $('seed').textContent = state.seed;
      $('camera').value = state.camera;
      $('simtime').textContent = `${state.sim_time.toFixed(2)} s`;
      const image = await fetch('/api/frame', {signal:AbortSignal.timeout(3000)});
      if (!image.ok) throw new Error('Camera frame unavailable');
      const next = URL.createObjectURL(await image.blob());
      $('frame').src = next;
      if (frameURL) URL.revokeObjectURL(frameURL);
      frameURL = next;
    }
  } catch (error) {
    ready = false;
    updateControls();
    $('status').textContent = 'Disconnected';
    $('error').textContent = `${error.message}. Check the server and forwarded port. Reconnecting…`;
  } finally { setTimeout(poll, 100); }
}
updateControls();
poll();
