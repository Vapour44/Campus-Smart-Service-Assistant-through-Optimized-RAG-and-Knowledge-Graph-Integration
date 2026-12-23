const form = document.querySelector('#question-form');
const input = document.querySelector('#query');
const send = document.querySelector('#send');
const messages = document.querySelector('#messages');
const notice = document.querySelector('#notice');
const sourcesPanel = document.querySelector('#sources');
const sourceCount = document.querySelector('#source-count');
const defaultSend = send.textContent;

function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
}

function showNotice(text = '', error = false) {
    notice.textContent = text;
    notice.hidden = !text;
    notice.classList.toggle('error', error);
}

function showSources(sources, scroll = false) {
    sourcesPanel.replaceChildren();
    sourceCount.textContent = String(sources.length);
    if (!sources.length) {
        sourcesPanel.append(node('p', 'No cited evidence for this answer.', 'sources-empty'));
    }
    sources.forEach((source, index) => {
        const card = node('article', '', 'source-card');
        card.append(node('span', `Source ${index + 1}`, 'source-number'), node('h3', source.title));
        card.append(node('p', source.location));
        if (source.printed_page) card.append(node('p', `Printed page ${source.printed_page}`));
        if (source.academic_session) card.append(node('p', `Session ${source.academic_session}`));
        card.append(node('p', `Source ID ${source.id}`));
        if (source.url) {
            try {
                const url = new URL(source.url);
                if (['https:', 'http:'].includes(url.protocol)) {
                    const link = node('a', 'Open official source ↗');
                    link.href = url.href;
                    link.target = '_blank';
                    link.rel = 'noopener noreferrer';
                    card.append(link);
                }
            } catch { /* Invalid or unavailable URLs are omitted. */ }
        }
        sourcesPanel.append(card);
    });
    if (scroll && window.innerWidth <= 850) document.querySelector('#sources-panel').scrollIntoView({behavior: 'smooth'});
}

function addMessage(role, text, response = null) {
    document.querySelector('#welcome')?.remove();
    const message = node('article', '', `message ${role}`);
    message.append(node('div', role === 'user' ? 'You' : 'Academic Assistant', 'message-title'));
    message.append(node('div', text, 'message-text'));
    if (response) {
        const meta = node('div', '', 'message-meta');
        meta.append(node('span', `Configuration ${response.configuration}`), node('span', `Request ${response.request_id}`));
        if (response.sources.length) {
            const button = node('button', `View sources (${response.sources.length})`, 'source-button');
            button.type = 'button';
            button.addEventListener('click', () => showSources(response.sources, true));
            meta.append(button);
        }
        message.append(meta);
    }
    messages.append(message);
    messages.scrollTop = messages.scrollHeight;
    return message;
}

input.addEventListener('input', () => {
    document.querySelector('#counter').textContent = `${input.value.length} / 500 characters`;
});

form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const query = input.value.trim();
    if (!query || query.length > 500) {
        showNotice('Enter a question between 1 and 500 characters.', true);
        return;
    }
    showNotice();
    showSources([]);
    addMessage('user', query);
    input.value = '';
    input.dispatchEvent(new Event('input'));
    send.disabled = true;
    form.setAttribute('aria-busy', 'true');
    send.textContent = 'Searching…';
    const pending = addMessage('assistant', 'Searching approved documents and preparing an answer…');
    try {
        const response = await fetch('/ask', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query, language: document.querySelector('#language').value}),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail?.message || 'The request failed. Please try again.');
        pending.remove();
        addMessage('assistant', result.answer, result);
        showSources(result.sources);
        if (!result.sources.length) showNotice('No verified supporting source was returned.');
    } catch (error) {
        pending.remove();
        showNotice(error.message || 'Unable to connect. Please try again.', true);
        input.value = query;
        input.dispatchEvent(new Event('input'));
    } finally {
        send.disabled = false;
        send.textContent = defaultSend;
        form.removeAttribute('aria-busy');
        input.focus();
    }
});
