// The rule-based English to BSL gloss converter, which the extension uses for
// captions and the website uses when Groq gives no translation.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../../signlytic-extension/gloss/converter.js'));
const converter = import('data:text/javascript;base64,' + source.toString('base64'));

for (const [english, glosses] of [
  ['We will go home', 'WILL WE GO HOME'],
  ["I'll call you", 'WILL I CALL YOU'],
  ["They won't come", 'WILL THEY NOT COME'],
  ['Shall we eat?', 'WILL WE EAT'],
  ['Will you come?', 'WILL YOU COME'],
  ['You will eat and we will sleep', 'WILL YOU EAT AND WE SLEEP'],
]) {
  test(`the future is signed once: ${english}`, async () => {
    const { textToGloss } = await converter;
    assert.equal(textToGloss(english).join(' '), glosses);
  });
}

test('words that change the meaning are kept beside the future marker', async () => {
  const { textToGloss } = await converter;
  assert.equal(textToGloss('We might go home').join(' '), 'WILL WE MIGHT GO HOME');
  assert.equal(textToGloss('We could go home').join(' '), 'WILL WE COULD GO HOME');
});

test('a sentence about now or the past gets no future marker', async () => {
  const { textToGloss } = await converter;
  assert.equal(textToGloss('We like tea').join(' '), 'WE LIKE TEA');
  assert.equal(textToGloss('We walked home').join(' '), 'FINISH WE WALK HOME');
});
