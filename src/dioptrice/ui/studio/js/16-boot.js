/* ============================================================================
   11. ANIMATION LOOP & BOOT
   ============================================================================ */
function animationLoop() {
  if (State.orbitTurntable) { World3D.theta += 0.008; render3DViewport(); }
  requestAnimationFrame(animationLoop);
}

document.addEventListener('DOMContentLoaded', () => {
  try {
    initDefaultModelAndCameras();
    solveModelHierarchy();
    populateDefaultCorrespondences();
  populateDefaultHorizons();
    State.groundTruth = captureSnapshot();
    bindEvents();
    solverLog('Dioptrice Studio ready (0.00 px RMS).', 'ok');
    refreshAllViews();
    requestAnimationFrame(animationLoop);
  } catch (err) {
    console.error('Dioptrice Studio error:', err);
    document.body.innerHTML = `<div style="padding:24px;color:#fda4af;font-family:monospace;">Initialization Error: ${err.message}</div>`;
  }
});
