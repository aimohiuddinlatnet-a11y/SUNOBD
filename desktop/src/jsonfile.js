'use strict';
const fs = require('node:fs');
const fsp = require('node:fs/promises');

/** JSON.parse that tolerates a UTF-8 byte order mark (Windows PowerShell's Set-Content/Out-File -Encoding utf8 writes one). */
const parseJson = (text) => JSON.parse(String(text).replace(/^\uFEFF/, ''));
const readJsonSync = (file) => parseJson(fs.readFileSync(file, 'utf8'));
const readJson = async (file) => parseJson(await fsp.readFile(file, 'utf8'));

module.exports = { parseJson, readJsonSync, readJson };
