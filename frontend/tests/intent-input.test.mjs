import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

let server;
let markup;

before(async () => {
  server = await createServer({
    server: { middlewareMode: true, hmr: false },
    // This test renders on the server; no browser dependency scan is needed.
    optimizeDeps: { noDiscovery: true, include: [] },
    appType: 'custom',
  });
  const { default: IntentExecutor } = await server.ssrLoadModule(
    '/src/components/IntentExecutor.tsx',
  );
  markup = renderToStaticMarkup(createElement(IntentExecutor));
});

after(async () => {
  await server?.close();
});

test('the command input renders its hint with the placeholder style', () => {
  const input = markup.match(/<input\b[^>]*>/)?.[0];
  assert.ok(input, 'the command input must be rendered');
  assert.match(input, /placeholder="Tell the AI what to build or analyze\.\.\."/);
  assert.match(input, /class="[^"]*\bplaceholder-gray-400\b/);
  assert.doesNotMatch(input, /\sactual=|\bactual-gray-400\b/);
});

test('an empty command starts editable with execution disabled', () => {
  const input = markup.match(/<input\b[^>]*>/)?.[0];
  const executeButton = markup.match(/<button\b[^>]*>/)?.[0];
  assert.ok(input);
  assert.ok(executeButton);
  assert.match(input, /value=""/);
  assert.doesNotMatch(input, /\sdisabled(?:=|\s|>)/);
  assert.match(executeButton, /\sdisabled=""/);
});
