const choices = document.querySelector('#questions');
function showExample(index) {
    const example = capture.examples[index];
    for (const [i, button] of Array.from(choices.children).entries()) {
        button.setAttribute('aria-pressed', String(i === index));
    }
    document.querySelector('#decision').textContent = example.status === 'abstained'
        ? 'Answer withheld' : example.status.replaceAll('_', ' ');
    document.querySelector('#question').textContent = example.question;
    document.querySelector('#answer').textContent = example.answer;
    document.querySelector('#run').textContent = [capture.model, example.path, example.calls + ' model calls'].join(' · ');
    document.querySelector('#evidence-title').textContent = example.status === 'abstained' ? 'Closest passages' : 'Cited passages';
    const evidence = document.querySelector('#evidence');
    evidence.replaceChildren();
    for (const source of example.evidence) {
        const quote = document.createElement('blockquote');
        const link = document.createElement('a');
        link.href = 'mit-grading-notes.pdf#page=' + source.page;
        link.textContent = 'Source ' + source.number + ' · Page ' + source.page;
        const body = document.createElement('p');
        body.textContent = source.text.replace(/MIT REGISTRAR\s*\/\s*READING NOTES/, '').trim().replace(/\s+/g, ' ');
        quote.append(link, body);
        evidence.append(quote);
    }
    if (!example.evidence.length) evidence.textContent = 'The response cited no passages.';
}
for (const [i, example] of capture.examples.entries()) {
    const button = document.createElement('button');
    button.textContent = example.question;
    button.addEventListener('click', () => showExample(i));
    choices.append(button);
}
showExample(0);
