'use strict';
const { contextBridge, ipcRenderer } = require('electron');

// The first-run screen gets a small, explicit API. It has no access to Node or to the file system.
contextBridge.exposeInMainWorld('remiqora', {
  context: () => ipcRenderer.invoke('setup:context'),
  checks: (dir) => ipcRenderer.invoke('setup:checks', dir),
  chooseFolder: () => ipcRenderer.invoke('setup:choose-folder'),
  setRoot: (dir) => ipcRenderer.invoke('setup:set-root', dir),
  start: () => ipcRenderer.invoke('setup:start'),
  pause: () => ipcRenderer.invoke('setup:pause'),
  launch: () => ipcRenderer.invoke('setup:launch'),
  openExternal: (key) => ipcRenderer.invoke('setup:open-external', key),
  openLogs: () => ipcRenderer.invoke('setup:open-logs'),
  showData: () => ipcRenderer.invoke('setup:show-data'),
  setFeatures: (picked) => ipcRenderer.invoke('setup:set-features', picked),
  // a Hugging Face token for the Stable Audio 3 checkpoints: '' checks the one saved in the chosen folder
  checkHfToken: (token, models) => ipcRenderer.invoke('setup:hf-check', token, models),
  // or sign in to Hugging Face in the browser, which hands the app a token
  signInHf: (models) => ipcRenderer.invoke('setup:hf-signin', models),
  // the About and licences window (data comes from the main process; nothing is written)
  openAbout: () => ipcRenderer.invoke('about:open'),
  aboutData: () => ipcRenderer.invoke('about:data'),
  // D-R7-2: the visible "Set up Claude connection" button. No parameters; main shows its own consent dialog and answers
  // only the app's own main window.
  setupClaude: () => ipcRenderer.invoke('claude:setup'),
  // For the app itself (the same window shows it): what is installed, and adding a part left out at install.
  installed: () => ipcRenderer.invoke('app:features'),
  addFeatures: (ids) => ipcRenderer.invoke('app:add-features', ids),
  // First-run storage step: the eight storage roles (AI models, projects, voices, generated music, video scores, temp,
  // model cache, backups). get -> {roles, locations, file, editable}; set({role: path|null}) -> {ok, locations} | {ok:false, errors}
  storage: {
    get: () => ipcRenderer.invoke('storage:get'),
    choose: () => ipcRenderer.invoke('storage:choose'),
    set: (picked) => ipcRenderer.invoke('storage:set', picked),
  },
  // SYS-007: the per-launch token that lets the served UI fetch the rights session secret (main answers only a frame
  // that shows our own backend, never a web page). Not available in the setup page.
  l23Bootstrap: () => ipcRenderer.sendSync('l23:bootstrap-token'),
  onEvent: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on('setup:event', handler);
    return () => ipcRenderer.removeListener('setup:event', handler);
  },
});
