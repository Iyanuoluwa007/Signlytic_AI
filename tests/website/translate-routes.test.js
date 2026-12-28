// The website's translation routes, with stand-ins for Groq and Redis.
// Needs the website's packages: run npm ci in signlytic-ai-website first.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const SITE = path.join(__dirname, '../../signlytic-ai-website');
const ts = require(path.join(SITE, 'node_modules/typescript'));

// groq(): the reply Groq gives. Every request comes from one visitor.
function loadRoute(name, { groq, env = {} }) {
  const calls = { groq: 0, count: 0 };
  const fetch = async (url) => {
    if (url.startsWith('https://api.groq.com/')) {
      calls.groq++;
      return groq();
    }
    assert.equal(url, 'https://redis.test/pipeline');
    return Response.json([{ result: ++calls.count }, { result: 1 }]);
  };
  const NextResponse = { json: (data, init) => Response.json(data, init) };
  const process = {
    env: {
      NODE_ENV: 'production', GROQ_API_KEY: 'test',
      KV_REST_API_URL: 'https://redis.test', KV_REST_API_TOKEN: 'test', ...env,
    },
  };
  const loaded = {};
  const load = (file) => {
    if (loaded[file]) return loaded[file].exports;
    const module = (loaded[file] = { exports: {} });
    const { outputText } = ts.transpileModule(fs.readFileSync(path.join(SITE, file), 'utf8'), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, allowJs: true },
    });
    const require = (id) => {
      if (id === 'next/server') return { NextResponse };
      const local = id.replace('@/', '');
      return load(local.endsWith('.js') ? local : local + '.ts');
    };
    new Function('module', 'exports', 'require', 'fetch', 'process', 'console', outputText)(
      module, module.exports, require, fetch, process, { error() {} });
    return module.exports;
  };
  const { POST } = load(`app/api/${name}/route.ts`);
  const post = async (body) => {
    const res = await POST(new Request('https://site.test/', {
      method: 'POST', headers: { 'x-real-ip': '203.0.113.1' },
      body: typeof body === 'string' ? body : JSON.stringify(body),
    }));
    return { status: res.status, body: await res.json() };
  };
  return { post, calls };
}

const answer = (content) => () => Response.json({ choices: [{ message: { content } }] });
const SENTENCE = { text: 'Family, friend, phone.' };
const STAND_IN = { status: 200, body: { glosses: 'FAMILY FRIEND PHONE', rule_based: true } };

test("Groq's glosses are used when it answers", async () => {
  const { post } = loadRoute('english-to-glosses', { groq: answer('"Family phone will."') });
  assert.deepEqual(await post(SENTENCE), { status: 200, body: { glosses: 'FAMILY PHONE WILL' } });
});

for (const [name, groq] of [
  ['refuses', () => new Response('{}', { status: 429 })],
  ['cannot be reached', () => { throw new TypeError('fetch failed'); }],
  ['gives an empty answer', answer('')],
  ['sends something that is not JSON', () => new Response('oops')],
]) {
  test(`the sentence is still turned into glosses when Groq ${name}`, async () => {
    const { post, calls } = loadRoute('english-to-glosses', { groq });
    assert.deepEqual(await post(SENTENCE), STAND_IN);
    assert.equal(calls.groq, 1);
  });
}

test('the same happens without a Groq key', async () => {
  const { post, calls } = loadRoute('english-to-glosses', { groq: answer('X'), env: { GROQ_API_KEY: '' } });
  assert.deepEqual(await post(SENTENCE), STAND_IN);
  assert.equal(calls.groq, 0);
});

test("one visitor cannot use up the site's 10 Groq requests a minute", async () => {
  const { post, calls } = loadRoute('english-to-glosses', { groq: answer('FAMILY PHONE WILL') });
  const replies = [];
  for (let i = 0; i < 12; i++) replies.push(await post(SENTENCE));
  assert.ok(replies.every((r) => r.status === 200));
  assert.equal(calls.groq, 8);
  assert.deepEqual(replies.at(-1), STAND_IN);
});

test('glosses to English, which has no stand-in here, refuses a visitor over the limit', async () => {
  const { post, calls } = loadRoute('glosses-to-english', { groq: answer('My family will phone.') });
  const replies = [];
  for (let i = 0; i < 9; i++) replies.push(await post({ glosses: 'FAMILY PHONE WILL' }));
  assert.deepEqual(replies[0], { status: 200, body: { english: 'My family will phone.' } });
  assert.equal(replies[8].status, 429);
  assert.equal(calls.groq, 8);
});

test('unusable requests are refused before they are counted', async () => {
  for (const [route, field] of [['english-to-glosses', 'text'], ['glosses-to-english', 'glosses']]) {
    const { post, calls } = loadRoute(route, { groq: answer('X') });
    for (const body of ['{oops', 'null', {}, { [field]: 5 }, { [field]: ' ' }]) {
      assert.equal((await post(body)).status, 400);
    }
    assert.equal((await post({ [field]: 'x'.repeat(501) })).status, 413);
    assert.deepEqual(calls, { groq: 0, count: 0 });
  }
});
