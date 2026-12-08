import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { REVISION } from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { version as viteVersion } from 'vite';

const lock = JSON.parse(await readFile(new URL('../package-lock.json', import.meta.url), 'utf8'));
assert.equal(REVISION, '186');
assert.equal(viteVersion, '8.3.5');
assert.equal(lock.packages['node_modules/three'].version, '0.186.0');
assert.equal(lock.packages['node_modules/vite'].version, '8.3.5');
for (const symbol of [EffectComposer, RenderPass, UnrealBloomPass, OutputPass]) assert.equal(typeof symbol, 'function');
console.log(JSON.stringify({ node: process.version, three: '0.186.0', vite: viteVersion, addonImports: 'passed', lockfile: 'passed' }, null, 2));
