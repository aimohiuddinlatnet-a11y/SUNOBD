'use strict';
// One source of truth for how this build names itself (D-R8-3): package.json "version" (semver, unchanged) plus
// "releaseStage" ("Beta"). About, the window title, the backend's /api/system/about and the installer's visible
// strings all show this label; productName, appId and the data / uninstall identities are NOT derived from it.
const pkg = require('../package.json');

const label = () => (pkg.releaseStage ? `v${pkg.version} ${pkg.releaseStage}` : `v${pkg.version}`);

module.exports = { releaseLabel: label, releaseStage: pkg.releaseStage || '', appVersion: pkg.version, windowTitle: () => `L23 Music Studio ${label()}` };
