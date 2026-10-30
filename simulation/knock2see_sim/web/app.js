const $ = id => document.getElementById(id);
let state = {}, ready = false, active = null, inflight = false, frameURL = null;
// Serialize commands so stop/reset cannot be overtaken by an older move.
let commands = Promise.resolve();
function send(data) {
  commands = commands.catch(() => {}).then(async () => {
    const response = await fetch('/api/command', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data), signal:AbortSignal.timeout(1500)});
    if (!response.ok) throw new Error((await response.json()).error || 'Command failed');
  });
  commands.catch(error => { $('error').textContent = error.message; });
  return commands;
}
function stop() {
  active = null;
  document.querySelectorAll('.active').forEach(el => el.classList.remove('active'));
  return send({command:'stop'});
}
function start(button) {
  if (!ready || state.status !== 'running') return;
  active = button;
  document.querySelectorAll('.active').forEach(el => el.classList.remove('active'));
  button.classList.add('active');
  pulse();
}
function pulse() {
  if (!active || inflight) return;
  const action = [0,0,0,0,0,0];
  action[Number(active.dataset.axis)] = Number(active.dataset.sign) * Number($('speed').value);
  inflight = true;
  send({command:'move', action}).catch(() => { active = null; }).finally(() => { inflight = false; });
}
setInterval(pulse, 100);
document.querySelectorAll('[data-axis]').forEach(button => {
  button.addEventListener('pointerdown', event => { event.preventDefault(); button.setPointerCapture(event.pointerId); start(button); });
  button.addEventListener('pointerup', stop);
  button.addEventListener('pointercancel', stop);
  button.addEventListener('lostpointercapture', () => { if (active === button) stop(); });
});
const keys = {w:[0,1],s:[0,-1],a:[1,1],d:[1,-1],e:[2,1],q:[2,-1],i:[3,1],k:[3,-1],j:[4,1],l:[4,-1],u:[5,1],o:[5,-1]};
document.addEventListener('keydown', event => {
  if (['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName)) return;
  const key = event.key.toLowerCase();
  if (key === ' ') { event.preventDefault(); stop(); return; }
  if (event.repeat) return;
  if (keys[key]) { event.preventDefault(); const [axis,sign] = keys[key]; start(document.querySelector(`[data-axis="${axis}"][data-sign="${sign}"]`)); }
  if (key === 'g' && ready) send({command:'gripper', value: state.gripper === 'open' ? 1 : -1});
});
document.addEventListener('keyup', event => { if (keys[event.key.toLowerCase()]) stop(); });
window.addEventListener('blur', stop);
document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
$('stop').onclick = stop;
$('open').onclick = () => send({command:'gripper', value:-1});
$('close').onclick = () => send({command:'gripper', value:1});
$('reset').onclick = () => { stop(); send({command:'reset'}); };
$('pause').onclick = () => { stop(); send({command:state.status === 'paused' ? 'resume' : 'pause'}); };
$('camera').onchange = () => send({command:'camera', camera:$('camera').value});
$('speed').oninput = () => { $('speed-value').value = Number($('speed').value).toFixed(2); };
async function poll() {
  try {
    const response = await fetch('/api/state', {signal:AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error('Server unavailable');
    state = await response.json();
    ready = ['running','paused'].includes(state.status);
    $('status').textContent = state.status === 'running' ? '● Connected · running' : state.status;
    $('controls').disabled = !ready || state.status === 'paused';
    $('pause').disabled = !ready;
    $('reset').disabled = !ready;
    $('pause').textContent = state.status === 'paused' ? 'Resume' : 'Pause';
    $('error').textContent = state.status === 'error' ? state.message : '';
    $('loading').hidden = ready;
    if (!ready) $('loading').textContent = state.message || 'Connecting…';
    if (ready) {
      $('position').textContent = state.eef_position.map((n,i) => `${'XYZ'[i]} ${n.toFixed(3)}`).join('   ');
      $('gripper-state').textContent = state.gripper;
      $('seed').textContent = state.seed;
      $('simtime').textContent = `${state.sim_time.toFixed(2)} s`;
      const image = await fetch('/api/frame', {signal:AbortSignal.timeout(3000)});
      if (!image.ok) throw new Error('Camera frame unavailable');
      const next = URL.createObjectURL(await image.blob());
      $('frame').src = next;
      if (frameURL) URL.revokeObjectURL(frameURL);
      frameURL = next;
    }
  } catch (error) {
    ready = false; active = null; $('controls').disabled = true;
    $('status').textContent = 'Disconnected';
    $('error').textContent = `${error.message}. Check the server and forwarded port. Reconnecting…`;
  } finally { setTimeout(poll, 100); }
}
poll();
