const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const pageType = document.body.dataset.page || "home";
const manifest = window.CONTENT_MANIFEST || { blogs: [], album: [] };
const SITE_URL = "https://knight46.github.io";
const SITE_ASSET_VERSION = "20261018050544";
const RESUME_PACKET = {
    path: `src/documents/resume-packet.bin?v=${SITE_ASSET_VERSION}`,
    salt: "Ok0RgEDtDOhjYyGbH6HKXg==",
    iv: "I6cezrX1S/OeGJ7/",
    iterations: 310000,
    filename: "AzathothLXL-detailed-resume.pdf"
};
const ALL_CATEGORY = "ALL";
const PREF_KEY = "azathoth-hud-prefs";
const COMPACT_QUERY = "(max-width: 900px)";

/* Escape is shared by several overlays; the first handler that returns true wins. */
const escapeHandlers = [];

/* The inline boot loader (index.html) exposes a progress hook; the manifest is loaded by now. */
function bootMark(name) {
    if (typeof window.__bootMark === "function") {
        window.__bootMark(name);
    }
}

bootMark("manifest");

/* =====================================================================
   Utilities
   ===================================================================== */

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function pad(value, size = 3) {
    return String(value).padStart(size, "0");
}

function formatDate(dateString) {
    const value = String(dateString || "");
    const plain = value.match(/^(\d{4})-(\d{2})-(\d{2})$/);
    if (plain) {
        return `${plain[1]}.${plain[2]}.${plain[3]}`;
    }

    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
        return escapeHtml(value);
    }

    return `${date.getFullYear()}.${pad(date.getMonth() + 1, 2)}.${pad(date.getDate(), 2)}`;
}

function absoluteSiteUrl(path = "") {
    if (/^https?:\/\//.test(path)) {
        return path;
    }

    return `${SITE_URL}/${String(path).replace(/^\.?\//, "")}`;
}

function setMeta(selector, attribute, value) {
    const element = document.head.querySelector(selector);
    if (element) {
        element.setAttribute(attribute, value);
    }
}

function updatePageMeta({ title, description, url, image }) {
    if (title) {
        document.title = title;
        setMeta('meta[property="og:title"]', "content", title);
    }

    if (description) {
        setMeta('meta[name="description"]', "content", description);
        setMeta('meta[property="og:description"]', "content", description);
    }

    if (url) {
        setMeta('link[rel="canonical"]', "href", url);
        setMeta('meta[property="og:url"]', "content", url);
    }

    if (image) {
        setMeta('meta[property="og:image"]', "content", absoluteSiteUrl(image));
    }
}

function renderTagRow(tags) {
    if (!tags || !tags.length) {
        return "";
    }

    return `<div class="tag-row">${tags.map((tag) => `<span>${escapeHtml(tag)}</span>`).join("")}</div>`;
}

const SCRAMBLE_GLYPHS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#%&/<>=+";

/* Reveal text left to right with a short head of random glyphs ("decoding"). */
function scrambleText(element, text, duration = 480) {
    if (!element) {
        return;
    }

    window.cancelAnimationFrame(element.__scrambleFrame || 0);
    if (!prefs.get("motion")) {
        element.textContent = text;
        return;
    }

    const chars = Array.from(text);
    const started = performance.now();
    const step = (now) => {
        const progress = Math.min(1, (now - started) / duration);
        const revealed = Math.floor(progress * chars.length);
        let output = chars.slice(0, revealed).join("");
        const head = Math.min(chars.length - revealed, 6);
        for (let i = 0; i < head; i += 1) {
            const original = chars[revealed + i];
            output += original === " " ? " " : SCRAMBLE_GLYPHS[Math.floor(Math.random() * SCRAMBLE_GLYPHS.length)];
        }
        element.textContent = output;
        if (progress < 1) {
            element.__scrambleFrame = window.requestAnimationFrame(step);
        } else {
            element.textContent = text;
        }
    };
    element.__scrambleFrame = window.requestAnimationFrame(step);
}

function readingStats(markdown) {
    const text = String(markdown || "")
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/!\[[^\]]*\]\([^)]*\)/g, " ");
    const cjk = (text.match(/[\u3400-\u9fff]/g) || []).length;
    const words = (text.replace(/[\u3400-\u9fff]/g, " ").match(/[A-Za-z0-9_]+/g) || []).length;
    const minutes = Math.max(1, Math.round(cjk / 400 + words / 230));
    return `≈${minutes} MIN READ`;
}

function scrollProgress(element) {
    const max = element.scrollHeight - element.clientHeight;
    if (max <= 4) {
        return 0;
    }

    return Math.min(1, Math.max(0, element.scrollTop / max));
}

/* =====================================================================
   Markdown — a compact CommonMark / GFM-style renderer.
   Blocks: ATX headings, ``` and ~~~ fences, indented code, \[ \] / $$ math,
   tables, nested + ordered + task lists, blockquotes, rules, paragraphs.
   Inline: code spans, \( \) math, <autolinks> and bare URLs, links and
   images (titles, balanced parens, spaces in paths), backslash escapes,
   strong / em / del with CJK-friendly delimiters.
   Everything is HTML-escaped; raw HTML in posts is shown as text.
   ===================================================================== */

const MD_TOKEN = "\u0000";
const MD_HEADING = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$/;
const MD_RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const MD_QUOTE = /^ {0,3}>/;
const MD_MATH_OPEN = /^ {0,3}(\\\[|\$\$)(.*)$/;
const MD_TABLE_DELIM = /^ {0,3}\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;
const MD_ALERTS = { NOTE: "NOTE", TIP: "TIP", IMPORTANT: "IMPORTANT", WARNING: "WARNING", CAUTION: "CAUTION" };

function mdStash(store, html) {
    store.push(html);
    return `${MD_TOKEN}${store.length - 1}${MD_TOKEN}`;
}

function mdRestore(text, store) {
    let output = text;
    // Stashed fragments can contain further tokens (e.g. code inside a link), so resolve in passes.
    for (let pass = 0; pass < 12 && output.includes(MD_TOKEN); pass += 1) {
        output = output.replace(/\u0000(\d+)\u0000/g, (_, index) => store[Number(index)] ?? "");
    }
    return output;
}

// Plain text for attribute values (URLs, titles, alt text) that may carry tokens.
function mdPlain(text, store) {
    return mdRestore(text, store)
        .replace(/<[^>]*>/g, "")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/&amp;/g, "&");
}

function mdSafeUrl(url) {
    const value = String(url || "").trim();
    return /^(?:javascript|vbscript|data(?!:image\/))\s*:/i.test(value) ? "#" : value;
}

function mdAnchor(href, innerHtml, title) {
    const url = mdSafeUrl(href);
    const external = /^(?:https?:)?\/\//i.test(url);
    const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
    const targetAttr = external ? ' target="_blank" rel="noreferrer"' : "";
    return `<a href="${escapeHtml(url)}"${titleAttr}${targetAttr}>${innerHtml}</a>`;
}

function mdMathHtml(tex, display, block) {
    const source = String(tex).trim();
    const tag = block ? "div" : "span";
    const kind = display ? "math-display" : "math-inline";
    return `<${tag} class="math ${kind}" data-tex="${escapeHtml(source)}">${escapeHtml(source)}</${tag}>`;
}

// Code spans: a run of N backticks closes only on a run of exactly N.
function mdCodeSpans(text, store) {
    let output = "";
    let index = 0;
    while (index < text.length) {
        const char = text[index];
        if (char === "\\" && text[index + 1] === "`") {
            output += mdStash(store, "`");
            index += 2;
            continue;
        }
        if (char !== "`") {
            output += char;
            index += 1;
            continue;
        }

        let size = 0;
        while (text[index + size] === "`") {
            size += 1;
        }
        const fence = "`".repeat(size);
        let close = -1;
        let search = index + size;
        while (search < text.length) {
            const at = text.indexOf(fence, search);
            if (at < 0) {
                break;
            }
            let run = 0;
            while (text[at + run] === "`") {
                run += 1;
            }
            if (run === size) {
                close = at;
                break;
            }
            search = at + run;
        }

        if (close < 0) {
            output += fence;
            index += size;
            continue;
        }

        let code = text.slice(index + size, close).replace(/\n/g, " ");
        if (code.length > 2 && code.startsWith(" ") && code.endsWith(" ") && code.trim()) {
            code = code.slice(1, -1);
        }
        output += mdStash(store, `<code>${escapeHtml(code)}</code>`);
        index = close + size;
    }
    return output;
}

function mdMatchBracket(text, open) {
    let depth = 0;
    for (let index = open; index < text.length; index += 1) {
        if (text[index] === "[") {
            depth += 1;
        } else if (text[index] === "]") {
            depth -= 1;
            if (depth === 0) {
                return index;
            }
        }
    }
    return -1;
}

// "(destination "optional title")" with balanced parentheses; spaces in paths are tolerated.
function mdLinkTail(text, open) {
    let depth = 0;
    for (let index = open; index < text.length; index += 1) {
        const char = text[index];
        if (char === "\n") {
            return null;
        }
        if (char === "(") {
            depth += 1;
        } else if (char === ")") {
            depth -= 1;
            if (depth === 0) {
                let destination = text.slice(open + 1, index).trim();
                let title = "";
                const titled = destination.match(/^([\s\S]*?)\s+(?:"([^"]*)"|'([^']*)')$/);
                if (titled) {
                    destination = titled[1].trim();
                    title = titled[2] ?? titled[3] ?? "";
                }
                if (destination.startsWith("<") && destination.endsWith(">")) {
                    destination = destination.slice(1, -1);
                }
                return { end: index + 1, destination, title };
            }
        }
    }
    return null;
}

function mdLinks(text, store) {
    let output = "";
    let index = 0;
    while (index < text.length) {
        const isImage = text[index] === "!" && text[index + 1] === "[";
        if (text[index] !== "[" && !isImage) {
            output += text[index];
            index += 1;
            continue;
        }

        const open = isImage ? index + 1 : index;
        const close = mdMatchBracket(text, open);
        const tail = close >= 0 && text[close + 1] === "(" ? mdLinkTail(text, close + 1) : null;
        if (!tail) {
            output += text[index];
            index += 1;
            continue;
        }

        const label = text.slice(open + 1, close);
        const href = mdSafeUrl(mdPlain(tail.destination, store));
        const title = mdPlain(tail.title, store);
        if (isImage) {
            const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
            output += mdStash(store, `<img src="${escapeHtml(href)}" alt="${escapeHtml(mdPlain(label, store))}"${titleAttr} loading="lazy">`);
        } else {
            const inner = mdEmphasis(escapeHtml(mdLinks(label, store)));
            output += mdStash(store, mdAnchor(href, inner, title));
        }
        index = tail.end;
    }
    return output;
}

// Sentence punctuation (ASCII or CJK) and unbalanced ")" are not part of a bare URL.
function mdTrimUrl(url) {
    let end = url.length;
    while (end > 0) {
        const char = url[end - 1];
        if (/[.,;:!?'"*_~]/.test(char)) {
            end -= 1;
            continue;
        }
        if (char === ")") {
            const head = url.slice(0, end);
            if ((head.match(/\(/g) || []).length < (head.match(/\)/g) || []).length) {
                end -= 1;
                continue;
            }
        }
        break;
    }
    return [url.slice(0, end), url.slice(end)];
}

function mdEmphasis(html) {
    return html
        .replace(/~~(?=\S)([\s\S]*?\S)~~/g, "<del>$1</del>")
        .replace(/\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/g, "<strong><em>$1</em></strong>")
        .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|[^\w])__(?=\S)([\s\S]*?\S)__(?!\w)/g, "$1<strong>$2</strong>")
        .replace(/(^|[^\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![\w*])/g, "$1<em>$2</em>")
        .replace(/(^|[^\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)/g, "$1<em>$2</em>");
}

function mdDecodeEntities(text) {
    return text
        .replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)))
        .replace(/&#x([0-9a-f]+);/gi, (_, code) => String.fromCodePoint(parseInt(code, 16)))
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"')
        .replace(/&nbsp;/g, "\u00a0")
        .replace(/&amp;/g, "&");
}

function mdInline(source, store) {
    let text = mdCodeSpans(String(source), store);

    // Posts sometimes use a literal <code>…</code>; it is the only raw HTML tag honoured.
    text = text.replace(/<code>([\s\S]*?)<\/code>/gi, (_, code) => {
        return mdStash(store, `<code>${escapeHtml(mdDecodeEntities(code))}</code>`);
    });

    text = text
        .replace(/\\\[([\s\S]+?)\\\]/g, (_, tex) => mdStash(store, mdMathHtml(tex, true, false)))
        .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => mdStash(store, mdMathHtml(tex, true, false)))
        .replace(/\\\(([\s\S]+?)\\\)/g, (_, tex) => mdStash(store, mdMathHtml(tex, false, false)));

    text = text.replace(/<((?:https?|ftp):\/\/[^\s<>]+|mailto:[^\s<>]+)>/gi, (_, url) => {
        return mdStash(store, mdAnchor(url, escapeHtml(url.replace(/^mailto:/i, ""))));
    });

    text = text.replace(/\\([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, (_, char) => mdStash(store, escapeHtml(char)));
    text = mdLinks(text, store);

    text = text.replace(/https?:\/\/[^\s<>"'\u0000\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+/g, (match) => {
        const [url, rest] = mdTrimUrl(match);
        return mdStash(store, mdAnchor(url, escapeHtml(url))) + rest;
    });

    return mdEmphasis(escapeHtml(text))
        .replace(/(?: {2,}|\\)\n/g, "<br>")
        .replace(/\n/g, "<br>");
}

function renderInline(markdown) {
    const store = [];
    return mdRestore(mdInline(markdown, store), store);
}

/* ---------- blocks ---------- */

function mdIndent(line) {
    return line.match(/^ */)[0].length;
}

function mdFenceOpen(line) {
    const match = line.match(/^( {0,3})(`{3,}|~{3,})(.*)$/);
    if (!match || (match[2][0] === "`" && match[3].includes("`"))) {
        return null;
    }
    return {
        indent: match[1].length,
        char: match[2][0],
        size: match[2].length,
        lang: (match[3].trim().split(/\s+/)[0] || "").replace(/^\{?\.?|\}$/g, "")
    };
}

function mdFenceCloses(line, fence) {
    const match = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
    return Boolean(match && match[1][0] === fence.char && match[1].length >= fence.size);
}

function mdListItem(line) {
    const match = line.match(/^( {0,3})([-*+]|(\d{1,9})([.)]))( +|$)(.*)$/);
    if (!match) {
        return null;
    }
    const spaces = match[5].length;
    const content = match[6];
    const padding = !content || spaces > 4 ? 1 : spaces;
    return {
        indent: match[1].length,
        ordered: Boolean(match[3]),
        start: match[3] ? Number(match[3]) : 1,
        contentIndent: match[1].length + match[2].length + padding,
        content: spaces > 4 ? " ".repeat(spaces - 1) + content : content
    };
}

function mdSplitRow(line) {
    let row = line.trim();
    if (row.startsWith("|")) {
        row = row.slice(1);
    }
    if (row.endsWith("|") && !row.endsWith("\\|")) {
        row = row.slice(0, -1);
    }

    const cells = [];
    let cell = "";
    let inCode = false;
    for (let index = 0; index < row.length; index += 1) {
        const char = row[index];
        if (char === "\\" && row[index + 1] === "|") {
            cell += "|";
            index += 1;
            continue;
        }
        if (char === "`") {
            inCode = !inCode;
        }
        if (char === "|" && !inCode) {
            cells.push(cell.trim());
            cell = "";
            continue;
        }
        cell += char;
    }
    cells.push(cell.trim());
    return cells;
}

function mdIsTableStart(line, next) {
    if (next === undefined || !line.includes("|") || !next.includes("|") || !next.includes("-") || !MD_TABLE_DELIM.test(next)) {
        return false;
    }
    return mdSplitRow(line).length === mdSplitRow(next).length;
}

function mdStartsBlock(line, next) {
    const item = mdListItem(line);
    return Boolean(
        mdFenceOpen(line) ||
        MD_HEADING.test(line) ||
        MD_RULE.test(line) ||
        MD_QUOTE.test(line) ||
        MD_MATH_OPEN.test(line) ||
        (item && item.content.trim()) ||
        mdIsTableStart(line, next)
    );
}

function mdCodeBlock(code, lang) {
    const language = String(lang || "").replace(/[^\w+#.-]/g, "").slice(0, 24);
    const langAttr = language ? ` data-lang="${escapeHtml(language)}"` : "";
    const classAttr = language ? ` class="language-${escapeHtml(language)}"` : "";
    return `<pre${langAttr}><code${classAttr}>${escapeHtml(code.replace(/\s+$/, ""))}</code></pre>`;
}

function mdTable(header, aligns, rows) {
    const cell = (tag, text, index) => {
        const align = aligns[index] ? ` style="text-align:${aligns[index]}"` : "";
        return `<${tag}${align}>${renderInline(text || "")}</${tag}>`;
    };
    const head = `<tr>${header.map((text, index) => cell("th", text, index)).join("")}</tr>`;
    const body = rows.map((row) => `<tr>${header.map((_, index) => cell("td", row[index], index)).join("")}</tr>`).join("");
    return `<div class="md-table"><table><thead>${head}</thead>${body ? `<tbody>${body}</tbody>` : ""}</table></div>`;
}

function mdParagraph(lines, tight) {
    const html = renderInline(lines.map((line) => line.replace(/^\s+/, "")).join("\n"));
    // A paragraph made only of images becomes a figure (titles turn into captions).
    const bare = html.replace(/<br>/g, "").trim();
    if (bare && /^(?:<img [^>]*>\s*)+$/.test(bare)) {
        const captions = Array.from(bare.matchAll(/title="([^"]*)"/g), (match) => match[1]);
        return `<figure>${bare}${captions.length ? `<figcaption>${captions.join(" · ")}</figcaption>` : ""}</figure>`;
    }
    return tight ? html : `<p>${html}</p>`;
}

function mdHasInnerBlank(lines) {
    let fence = null;
    for (let index = 1; index < lines.length - 1; index += 1) {
        const line = lines[index];
        if (fence) {
            if (mdFenceCloses(line, fence)) {
                fence = null;
            }
            continue;
        }
        fence = mdFenceOpen(line);
        if (!fence && !line.trim() && lines[index - 1].trim()) {
            return true;
        }
    }
    return false;
}

function mdList(lines, start) {
    const first = mdListItem(lines[start]);
    const items = [];
    let index = start;
    let loose = false;

    while (index < lines.length) {
        const item = mdListItem(lines[index]);
        if (!item || item.ordered !== first.ordered) {
            break;
        }

        const body = [item.content];
        let afterBlank = false;
        index += 1;
        while (index < lines.length) {
            const line = lines[index];
            if (!line.trim()) {
                body.push("");
                afterBlank = true;
                index += 1;
                continue;
            }
            const indent = mdIndent(line);
            // Deeper-indented list markers nest even when they fall short of the content column.
            if (indent >= item.contentIndent || (indent >= item.indent + 2 && mdListItem(line))) {
                body.push(line.slice(Math.min(indent, item.contentIndent)));
                afterBlank = false;
                index += 1;
                continue;
            }
            if (afterBlank || mdStartsBlock(line, lines[index + 1])) {
                break;
            }
            body.push(line.trim());
            index += 1;
        }

        let trailingBlank = false;
        while (body.length > 1 && !body[body.length - 1].trim()) {
            body.pop();
            trailingBlank = true;
        }

        const task = body[0].match(/^\[([ xX])\][ \t]+/);
        if (task) {
            body[0] = body[0].slice(task[0].length);
        }
        items.push({ body, task: task ? { checked: task[1] !== " " } : null });
        if (mdHasInnerBlank(body)) {
            loose = true;
        }

        const next = index < lines.length ? mdListItem(lines[index]) : null;
        if (!next || next.ordered !== first.ordered) {
            break;
        }
        if (trailingBlank) {
            loose = true;
        }
    }

    const tag = first.ordered ? "ol" : "ul";
    const startAttr = first.ordered && first.start !== 1 ? ` start="${first.start}"` : "";
    const hasTasks = items.some((item) => item.task);
    const html = items.map((item) => {
        let inner = mdBlocks(item.body, !loose);
        if (item.task) {
            const box = `<input class="md-check" type="checkbox" disabled${item.task.checked ? " checked" : ""} aria-label="${item.task.checked ? "done" : "to do"}">`;
            inner = inner.startsWith("<p>") ? `<p>${box}${inner.slice(3)}` : box + inner;
        }
        return `<li${item.task ? ' class="task-item"' : ""}>${inner}</li>`;
    }).join("");

    return {
        html: `<${tag}${startAttr}${hasTasks ? ' class="task-list"' : ""}>${html}</${tag}>`,
        next: index
    };
}

function mdBlockquote(lines) {
    const alert = (lines[0] || "").trim().match(/^\[!(\w+)\]$/);
    const kind = alert && MD_ALERTS[alert[1].toUpperCase()];
    if (kind) {
        return `<blockquote class="md-alert md-alert-${kind.toLowerCase()}"><p class="md-alert-title">${kind}</p>${mdBlocks(lines.slice(1), false)}</blockquote>`;
    }
    return `<blockquote>${mdBlocks(lines, false)}</blockquote>`;
}

function mdBlocks(lines, tight) {
    const html = [];
    let index = 0;

    while (index < lines.length) {
        const line = lines[index];
        if (!line.trim()) {
            index += 1;
            continue;
        }

        const fence = mdFenceOpen(line);
        if (fence) {
            const body = [];
            const dedent = new RegExp(`^ {0,${fence.indent}}`);
            index += 1;
            while (index < lines.length && !mdFenceCloses(lines[index], fence)) {
                body.push(lines[index].replace(dedent, ""));
                index += 1;
            }
            index += 1;
            html.push(mdCodeBlock(body.join("\n"), fence.lang));
            continue;
        }

        const math = line.match(MD_MATH_OPEN);
        if (math) {
            const closer = math[1] === "$$" ? "$$" : "\\]";
            let end = -1;
            let tex = "";
            let after = "";
            const sameLine = math[2].indexOf(closer);
            if (sameLine >= 0) {
                end = index;
                tex = math[2].slice(0, sameLine);
                after = math[2].slice(sameLine + closer.length);
            } else {
                for (let probe = index + 1; probe < lines.length; probe += 1) {
                    const at = lines[probe].indexOf(closer);
                    if (at >= 0) {
                        end = probe;
                        tex = [math[2], ...lines.slice(index + 1, probe), lines[probe].slice(0, at)].join("\n");
                        after = lines[probe].slice(at + closer.length);
                        break;
                    }
                }
            }
            if (end >= 0) {
                html.push(mdMathHtml(tex, true, true));
                if (after.trim()) {
                    html.push(mdParagraph([after], tight));
                }
                index = end + 1;
                continue;
            }
        }

        const heading = line.match(MD_HEADING);
        if (heading) {
            const level = heading[1].length;
            html.push(`<h${level}>${renderInline(heading[2] || "")}</h${level}>`);
            index += 1;
            continue;
        }

        if (MD_RULE.test(line)) {
            html.push("<hr>");
            index += 1;
            continue;
        }

        if (mdIsTableStart(line, lines[index + 1])) {
            const header = mdSplitRow(line);
            const aligns = mdSplitRow(lines[index + 1]).map((cell) => {
                const left = cell.startsWith(":");
                const right = cell.endsWith(":");
                return left && right ? "center" : right ? "right" : left ? "left" : "";
            });
            const rows = [];
            index += 2;
            while (index < lines.length && lines[index].trim() && lines[index].includes("|") && !MD_QUOTE.test(lines[index]) && !mdFenceOpen(lines[index])) {
                rows.push(mdSplitRow(lines[index]));
                index += 1;
            }
            html.push(mdTable(header, aligns, rows));
            continue;
        }

        if (MD_QUOTE.test(line)) {
            const inner = [];
            while (index < lines.length) {
                const current = lines[index];
                if (MD_QUOTE.test(current)) {
                    inner.push(current.replace(/^ {0,3}> ?/, ""));
                    index += 1;
                    continue;
                }
                const previous = inner[inner.length - 1];
                if (current.trim() && previous && previous.trim() && !mdStartsBlock(current, lines[index + 1])) {
                    inner.push(current);
                    index += 1;
                    continue;
                }
                break;
            }
            html.push(mdBlockquote(inner));
            continue;
        }

        if (mdListItem(line)) {
            const list = mdList(lines, index);
            html.push(list.html);
            index = list.next;
            continue;
        }

        if (/^ {4,}\S/.test(line)) {
            const body = [];
            while (index < lines.length && (/^ {4}/.test(lines[index]) || !lines[index].trim())) {
                body.push(lines[index].slice(4));
                index += 1;
            }
            html.push(mdCodeBlock(body.join("\n"), ""));
            continue;
        }

        const paragraph = [line];
        index += 1;
        while (index < lines.length && lines[index].trim() && !mdStartsBlock(lines[index], lines[index + 1])) {
            paragraph.push(lines[index]);
            index += 1;
        }
        html.push(mdParagraph(paragraph, tight));
    }

    return html.join("");
}

function renderMarkdown(markdown) {
    if (!markdown || !String(markdown).trim()) {
        return "<p>NO DATA.</p>";
    }
    const lines = String(markdown)
        .replace(/\r\n?/g, "\n")
        .replace(/\t/g, "    ")
        .split("\n");
    return mdBlocks(lines, false) || "<p>NO DATA.</p>";
}

/* ---------- math typesetting (KaTeX, loaded only for posts that need it) ---------- */

const KATEX_ASSETS = {
    css: {
        href: "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css",
        integrity: "sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV"
    },
    js: {
        src: "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js",
        integrity: "sha384-XjKyOOlGwcjNTAIQHIpgOno0Hl1YQqzUOEleOLALmuqehneUG+vnGctmUb0ZY0l8"
    }
};
let katexLoading = null;

function loadKatex() {
    if (window.katex) {
        return Promise.resolve(window.katex);
    }
    if (!katexLoading) {
        katexLoading = new Promise((resolve, reject) => {
            const link = document.createElement("link");
            link.rel = "stylesheet";
            link.href = KATEX_ASSETS.css.href;
            link.integrity = KATEX_ASSETS.css.integrity;
            link.crossOrigin = "anonymous";
            document.head.appendChild(link);

            const script = document.createElement("script");
            script.src = KATEX_ASSETS.js.src;
            script.integrity = KATEX_ASSETS.js.integrity;
            script.crossOrigin = "anonymous";
            script.async = true;
            script.onload = () => (window.katex ? resolve(window.katex) : reject(new Error("KaTeX unavailable")));
            script.onerror = () => reject(new Error("KaTeX failed to load"));
            document.head.appendChild(script);
        }).catch((error) => {
            katexLoading = null;
            throw error;
        });
    }
    return katexLoading;
}

// Until KaTeX arrives (or if it cannot load) formulas stay readable as styled TeX source.
function typesetMath(root) {
    if (!root) {
        return;
    }
    const nodes = Array.from(root.querySelectorAll(".math[data-tex]:not(.is-typeset)"));
    if (!nodes.length) {
        return;
    }
    loadKatex()
        .then((katex) => {
            nodes.forEach((node) => {
                if (!node.isConnected) {
                    return;
                }
                try {
                    katex.render(node.dataset.tex, node, {
                        displayMode: node.classList.contains("math-display"),
                        throwOnError: false,
                        strict: "ignore"
                    });
                    node.classList.add("is-typeset");
                } catch {
                    node.classList.add("is-raw");
                }
            });
        })
        .catch(() => nodes.forEach((node) => node.classList.add("is-raw")));
}

// Articles usually open with "# <title>"; the window header already shows it.
function stripLeadingTitle(markdown, title) {
    const match = String(markdown || "").match(/^\s*#{1,2}\s+(.+)\r?\n/);
    if (match && match[1].trim() === String(title || "").trim()) {
        return markdown.slice(match[0].length);
    }
    return markdown;
}

function articleCoverDuplicatesBody(article) {
    if (!article.coverImage) {
        return true;
    }

    // Precomputed by the build so the cover can be decided before the body is loaded.
    if (typeof article.coverInBody === "boolean") {
        return article.coverInBody;
    }

    const firstMarkdownImage = String(article.markdown || "").match(/!\[[^\]]*\]\(([^)]+)\)/)?.[1] || "";
    return decodeURIComponent(firstMarkdownImage) === decodeURIComponent(article.coverImage);
}

function articleReadingStats(article) {
    return Number.isFinite(article.readingMinutes) ? `≈${article.readingMinutes} MIN READ` : readingStats(article.markdown);
}

/* =====================================================================
   Article bodies: the manifest only carries metadata; each article's
   Markdown lives in blogs/<slug>/content.js and is injected on demand.
   ===================================================================== */

const articleBodyRequests = new Map();

function loadArticleBody(article) {
    if (typeof article.markdown === "string") {
        return Promise.resolve(article.markdown);
    }
    if (!article.content) {
        return Promise.reject(new Error(`No body file listed for "${article.slug}".`));
    }

    if (!articleBodyRequests.has(article.slug)) {
        // A <script> (rather than fetch) keeps working when the site is opened from file://.
        const request = new Promise((resolve, reject) => {
            const script = document.createElement("script");
            script.src = article.content;
            script.async = true;
            script.onload = () => {
                script.remove();
                const entry = (window.CONTENT_POSTS || {})[article.slug];
                if (entry && typeof entry.markdown === "string") {
                    article.markdown = entry.markdown;
                    resolve(entry.markdown);
                } else {
                    reject(new Error(`Body file for "${article.slug}" did not register any Markdown.`));
                }
            };
            script.onerror = () => {
                script.remove();
                reject(new Error(`Could not load ${article.content}.`));
            };
            document.head.appendChild(script);
        });
        // Forget failures so a retry goes back to the network.
        request.catch(() => articleBodyRequests.delete(article.slug));
        articleBodyRequests.set(article.slug, request);
    }
    return articleBodyRequests.get(article.slug);
}

function prefetchArticle(slug) {
    const article = manifest.blogs.find((item) => item.slug === slug);
    if (article) {
        loadArticleBody(article).catch(() => {});
    }
}

const ARTICLE_LOADING_HTML = `
    <div class="doc-loading" role="status">
        <span class="doc-loading-bar" aria-hidden="true"><i></i></span>
        <span>DECODING SIGNAL · 正文加载中</span>
        <span class="doc-loading-lines" aria-hidden="true"><i></i><i></i><i></i></span>
    </div>
`;

// Shows a loading strip, then renders the article body into `target` once it arrives.
function fillArticleBody(target, article) {
    target.setAttribute("aria-busy", "true");
    target.innerHTML = ARTICLE_LOADING_HTML;

    loadArticleBody(article).then(
        (markdown) => {
            if (!target.isConnected) {
                return;
            }
            target.innerHTML = renderMarkdown(stripLeadingTitle(markdown, article.title));
            target.removeAttribute("aria-busy");
            typesetMath(target);
        },
        (error) => {
            console.error(error);
            if (!target.isConnected) {
                return;
            }
            target.removeAttribute("aria-busy");
            target.innerHTML = `
                <div class="doc-load-error" role="alert">
                    <p>SIGNAL LOST · 正文加载失败，请检查网络后重试。</p>
                    <button class="hud-button" type="button" data-retry-article>RETRY</button>
                </div>
            `;
            target.querySelector("[data-retry-article]").addEventListener("click", () => fillArticleBody(target, article));
        }
    );
}

/* =====================================================================
   Shared overlays: Escape routing, image lightbox, resume download
   ===================================================================== */

document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") {
        return;
    }

    for (const handler of escapeHandlers) {
        if (handler()) {
            event.preventDefault();
            return;
        }
    }
});

function setupImageFullscreen() {
    const shell = document.getElementById("image-fullscreen");
    const image = document.getElementById("image-fullscreen-img");
    if (!shell || !image) {
        return;
    }

    const selector = ".zoomable, .markdown-body img, .doc-cover img, #detail-cover-image";
    let previousOverflow = "";

    const close = () => {
        shell.hidden = true;
        image.removeAttribute("src");
        image.alt = "";
        document.body.style.overflow = previousOverflow;
    };

    const open = (sourceImage) => {
        const source = sourceImage.currentSrc || sourceImage.src;
        if (!source) {
            return;
        }

        previousOverflow = document.body.style.overflow;
        image.src = source;
        image.alt = sourceImage.alt || "";
        shell.hidden = false;
        document.body.style.overflow = "hidden";
    };

    document.addEventListener("click", (event) => {
        const sourceImage = event.target.closest(selector);
        if (!sourceImage || sourceImage.closest(".image-fullscreen")) {
            return;
        }

        event.preventDefault();
        open(sourceImage);
    });

    shell.querySelectorAll("[data-close-fullscreen-image]").forEach((element) => {
        element.addEventListener("click", close);
    });

    escapeHandlers.push(() => {
        if (shell.hidden) {
            return false;
        }

        close();
        return true;
    });
}

function base64ToBytes(value) {
    return Uint8Array.from(atob(value), (char) => char.charCodeAt(0));
}

async function decryptResumePacket(password) {
    const encryptedResponse = await fetch(RESUME_PACKET.path);
    if (!encryptedResponse.ok) {
        throw new Error("network");
    }

    const passwordBytes = new TextEncoder().encode(password);
    const baseKey = await crypto.subtle.importKey(
        "raw",
        passwordBytes,
        "PBKDF2",
        false,
        ["deriveKey"]
    );
    const key = await crypto.subtle.deriveKey(
        {
            name: "PBKDF2",
            salt: base64ToBytes(RESUME_PACKET.salt),
            iterations: RESUME_PACKET.iterations,
            hash: "SHA-256"
        },
        baseKey,
        {
            name: "AES-GCM",
            length: 256
        },
        false,
        ["decrypt"]
    );

    return crypto.subtle.decrypt(
        {
            name: "AES-GCM",
            iv: base64ToBytes(RESUME_PACKET.iv)
        },
        key,
        await encryptedResponse.arrayBuffer()
    );
}

function setupResumeDownload() {
    const modal = document.getElementById("resume-download-modal");
    const form = document.getElementById("resume-download-form");
    const passwordInput = document.getElementById("resume-password");
    const status = document.getElementById("resume-download-status");
    const submitButton = form ? form.querySelector(".resume-confirm-button") : null;

    if (!modal || !form || !passwordInput || !status || !submitButton) {
        return;
    }

    const setStatus = (message, isError = false) => {
        status.textContent = message;
        status.classList.toggle("is-error", isError);
    };

    const closeModal = () => {
        modal.hidden = true;
        form.reset();
        setStatus("");
    };

    const openModal = () => {
        modal.hidden = false;
        setStatus("");
        window.setTimeout(() => passwordInput.focus(), 80);
    };

    // The trigger lives inside a window that is created later, so delegate.
    document.addEventListener("click", (event) => {
        if (event.target.closest("[data-open-resume-download]")) {
            event.preventDefault();
            openModal();
        }
    });

    modal.querySelectorAll("[data-close-resume-download]").forEach((element) => {
        element.addEventListener("click", closeModal);
    });

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const password = passwordInput.value.trim();
        if (!password) {
            setStatus("ENTER THE ACCESS CODE.", true);
            passwordInput.focus();
            return;
        }

        submitButton.disabled = true;
        setStatus("VERIFYING · PREPARING DOWNLOAD ...");

        try {
            const pdfBuffer = await decryptResumePacket(password);
            const blob = new Blob([pdfBuffer], {
                type: "application/pdf"
            });
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.download = RESUME_PACKET.filename;
            document.body.appendChild(link);
            link.click();
            link.remove();
            window.setTimeout(() => URL.revokeObjectURL(url), 1200);
            closeModal();
        } catch (error) {
            const message = error && error.message === "network"
                ? "RESOURCE UNAVAILABLE. TRY AGAIN LATER."
                : "ACCESS DENIED. WRONG CODE.";
            setStatus(message, true);
            passwordInput.select();
        } finally {
            submitButton.disabled = false;
        }
    });

    escapeHandlers.push(() => {
        if (modal.hidden) {
            return false;
        }

        closeModal();
        return true;
    });
}

/* =====================================================================
   Preferences (motion / grid) — per-viewer convenience only
   ===================================================================== */

const prefs = (() => {
    const defaults = { motion: !prefersReducedMotion, grid: true };
    let stored = {};
    try {
        stored = JSON.parse(window.localStorage.getItem(PREF_KEY) || "{}") || {};
    } catch {
        stored = {};
    }

    const state = { ...defaults, ...stored };
    const listeners = new Set();

    return {
        get(key) {
            return Boolean(state[key]);
        },
        set(key, value) {
            state[key] = Boolean(value);
            try {
                window.localStorage.setItem(PREF_KEY, JSON.stringify(state));
            } catch {
                // Storage can be unavailable (private mode); the toggle still works for this visit.
            }
            listeners.forEach((listener) => listener(key, state[key]));
        },
        onChange(listener) {
            listeners.add(listener);
        }
    };
})();

/* =====================================================================
   Procedural visuals: value noise, terrain contours, spectrum, waveform
   ===================================================================== */

function createNoise(seed) {
    let s = (seed >>> 0) || 1;
    const random = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 4294967296;
    };

    const base = Array.from({ length: 256 }, (_, index) => index);
    for (let i = 255; i > 0; i -= 1) {
        const j = Math.floor(random() * (i + 1));
        [base[i], base[j]] = [base[j], base[i]];
    }

    const perm = new Uint8Array(512);
    for (let i = 0; i < 512; i += 1) {
        perm[i] = base[i & 255];
    }

    const values = new Float32Array(256);
    for (let i = 0; i < 256; i += 1) {
        values[i] = random();
    }

    const smooth = (t) => t * t * (3 - 2 * t);

    return (x, y = 0) => {
        const xi = Math.floor(x);
        const yi = Math.floor(y);
        const u = smooth(x - xi);
        const v = smooth(y - yi);
        const X = xi & 255;
        const Y = yi & 255;
        const a = values[perm[X + perm[Y]]];
        const b = values[perm[X + 1 + perm[Y]]];
        const c = values[perm[X + perm[Y + 1]]];
        const d = values[perm[X + 1 + perm[Y + 1]]];
        const top = a + (b - a) * u;
        const bottom = c + (d - c) * u;
        return top + (bottom - top) * v;
    };
}

function fbm(noise, x, y, octaves = 4) {
    let amplitude = 0.5;
    let frequency = 1;
    let sum = 0;
    let norm = 0;
    for (let octave = 0; octave < octaves; octave += 1) {
        sum += amplitude * noise(x * frequency, y * frequency);
        norm += amplitude;
        amplitude *= 0.5;
        frequency *= 2.03;
    }
    return sum / norm;
}

function trackCanvas(canvas, onResize) {
    const state = { canvas, ctx: canvas.getContext("2d"), w: 0, h: 0 };
    const apply = () => {
        // clientWidth/Height ignore transforms, so the boot entrance animation can't skew the size.
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        state.w = Math.max(1, canvas.clientWidth);
        state.h = Math.max(1, canvas.clientHeight);
        canvas.width = Math.round(state.w * dpr);
        canvas.height = Math.round(state.h * dpr);
        state.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        if (onResize) {
            onResize(state);
        }
    };

    if ("ResizeObserver" in window) {
        new ResizeObserver(apply).observe(canvas);
    } else {
        window.addEventListener("resize", apply);
    }

    apply();
    return state;
}

// Marching-squares edge pairs per cell case. Edges: 0 top, 1 right, 2 bottom, 3 left.
const CONTOUR_SEGMENTS = {
    1: [[3, 2]],
    2: [[2, 1]],
    3: [[3, 1]],
    4: [[0, 1]],
    5: [[3, 0], [2, 1]],
    6: [[0, 2]],
    7: [[3, 0]],
    8: [[3, 0]],
    9: [[0, 2]],
    10: [[0, 1], [3, 2]],
    11: [[0, 1]],
    12: [[3, 1]],
    13: [[2, 1]],
    14: [[3, 2]]
};

function drawTerrain(state) {
    const { ctx, w, h } = state;
    if (w < 4 || h < 4) {
        return;
    }

    const noise = createNoise(4211);
    const cell = 6;
    const cols = Math.ceil(w / cell) + 2;
    const rows = Math.ceil(h / cell) + 2;
    const field = new Float32Array(cols * rows);
    const scale = 1 / 230;
    let min = Infinity;
    let max = -Infinity;

    for (let y = 0; y < rows; y += 1) {
        for (let x = 0; x < cols; x += 1) {
            const px = x * cell * scale;
            const py = y * cell * scale;
            const wx = px + 0.9 * noise(px * 0.6 + 11.3, py * 0.6 + 3.1);
            const wy = py + 0.9 * noise(px * 0.6 + 7.7, py * 0.6 + 19.4);
            const value = fbm(noise, wx, wy, 5);
            field[y * cols + x] = value;
            min = Math.min(min, value);
            max = Math.max(max, value);
        }
    }

    const range = max - min || 1;
    for (let i = 0; i < field.length; i += 1) {
        field[i] = (field[i] - min) / range;
    }

    // Shaded relief rendered at cell resolution, then smoothed up to full size.
    const relief = document.createElement("canvas");
    relief.width = cols;
    relief.height = rows;
    const reliefCtx = relief.getContext("2d");
    const image = reliefCtx.createImageData(cols, rows);
    for (let y = 0; y < rows; y += 1) {
        for (let x = 0; x < cols; x += 1) {
            const index = y * cols + x;
            const left = field[y * cols + Math.max(x - 1, 0)];
            const right = field[y * cols + Math.min(x + 1, cols - 1)];
            const up = field[Math.max(y - 1, 0) * cols + x];
            const down = field[Math.min(y + 1, rows - 1) * cols + x];
            const shade = Math.max(-1, Math.min(1, (left - right + up - down) * 9));
            const elevation = Math.pow(field[index], 1.35);
            const offset = index * 4;
            image.data[offset] = 9 + elevation * 46 + shade * 14;
            image.data[offset + 1] = 21 + elevation * 72 + shade * 22;
            image.data[offset + 2] = 25 + elevation * 74 + shade * 22;
            image.data[offset + 3] = 255;
        }
    }
    reliefCtx.putImageData(image, 0, 0);

    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(relief, 0, 0, cols * cell, rows * cell);

    const levels = 22;
    ctx.lineWidth = 0.7;
    for (let levelIndex = 1; levelIndex < levels; levelIndex += 1) {
        const level = levelIndex / levels;
        ctx.beginPath();
        for (let y = 0; y < rows - 1; y += 1) {
            for (let x = 0; x < cols - 1; x += 1) {
                const a = field[y * cols + x];
                const b = field[y * cols + x + 1];
                const c = field[(y + 1) * cols + x + 1];
                const d = field[(y + 1) * cols + x];
                const code = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
                const segments = CONTOUR_SEGMENTS[code];
                if (!segments) {
                    continue;
                }

                const x0 = x * cell;
                const y0 = y * cell;
                const lerp = (p, q) => (level - p) / (q - p);
                const point = (edge) => {
                    if (edge === 0) return [x0 + cell * lerp(a, b), y0];
                    if (edge === 1) return [x0 + cell, y0 + cell * lerp(b, c)];
                    if (edge === 2) return [x0 + cell * lerp(d, c), y0 + cell];
                    return [x0, y0 + cell * lerp(a, d)];
                };

                segments.forEach(([from, to]) => {
                    const start = point(from);
                    const end = point(to);
                    ctx.moveTo(start[0], start[1]);
                    ctx.lineTo(end[0], end[1]);
                });
            }
        }
        ctx.strokeStyle = levelIndex % 5 === 0 ? "rgba(140, 226, 234, 0.42)" : "rgba(140, 226, 234, 0.2)";
        ctx.stroke();
    }
}

/* =====================================================================
   Signal FX — interchangeable canvas visualizations.
   The SIGNAL Rx panel and the user feed each pick a random effect on
   every load (never the one shown last time); clicking cycles through
   them. ?fx=<id> / ?wave=<id> pin an effect for previewing.
   ===================================================================== */

const FX_TAU = Math.PI * 2;
const FX_FONT = "'Share Tech Mono', Consolas, monospace";
const FX_STORE_KEY = "azathoth-hud-fx";
const FX_RGB = {
    cyan: "86, 208, 220",
    ice: "168, 241, 246",
    cream: "241, 229, 162",
    coral: "255, 90, 58",
    deep: "38, 80, 90",
    white: "236, 250, 250"
};

function fxColor(name, alpha = 1) {
    return `rgba(${FX_RGB[name]}, ${alpha})`;
}

function fxClamp(value, min = 0, max = 1) {
    return Math.min(max, Math.max(min, value));
}

function fxMod(value, size) {
    return ((value % size) + size) % size;
}

function fxRandom(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = state;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// Phosphor persistence: fade the previous frame toward transparent instead of clearing it.
function fxFade(ctx, w, h, amount) {
    ctx.save();
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = `rgba(0, 0, 0, ${amount})`;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
}

function fxText(ctx, text, x, y, color, align = "left", size = 10) {
    ctx.font = `${size}px ${FX_FONT}`;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
}

function fxBrackets(ctx, x, y, w, h, arm) {
    ctx.beginPath();
    ctx.moveTo(x, y + arm);
    ctx.lineTo(x, y);
    ctx.lineTo(x + arm, y);
    ctx.moveTo(x + w - arm, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + arm);
    ctx.moveTo(x + w, y + h - arm);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w - arm, y + h);
    ctx.moveTo(x + arm, y + h);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x, y + h - arm);
    ctx.stroke();
}

function fxPlate(ctx, x, y, w, h) {
    ctx.fillStyle = "rgba(5, 16, 19, 0.88)";
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = fxColor("cyan", 0.3);
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}

/* ---------- panel effects ---------- */

const SPECTRUM_LAYERS = [
    { color: "rgba(38, 80, 90, 0.95)", amp: 0.62, center: 0.55, spread: 0.5, freq: 0.022, speed: 0.18, seed: 1 },
    { color: "rgba(241, 229, 162, 0.95)", amp: 0.58, center: 0.2, spread: 0.2, freq: 0.05, speed: 0.45, seed: 2 },
    { color: "rgba(255, 90, 58, 0.95)", amp: 0.52, center: 0.32, spread: 0.13, freq: 0.065, speed: 0.6, seed: 3 },
    { color: "rgba(69, 198, 214, 0.95)", amp: 0.66, center: 0.62, spread: 0.27, freq: 0.085, speed: 0.75, seed: 4 },
    { color: "rgba(168, 241, 246, 0.9)", amp: 0.34, center: 0.8, spread: 0.17, freq: 0.15, speed: 1.05, seed: 5 }
];

// 01 — layered spectrum with peak-hold ticks and a sampling playhead.
function fxStrata({ ctx, w, h }, rng, noise) {
    const step = 3;
    const points = Math.ceil(w / step) + 2;
    const crest = new Float32Array(points);
    const bins = Math.max(8, Math.round(w / 30));
    const hold = new Float32Array(bins);
    const baseAt = (x) => h * (0.2 + 0.6 * (x / w));

    return {
        draw(t, dt) {
            ctx.clearRect(0, 0, w, h);
            crest.fill(0);

            SPECTRUM_LAYERS.forEach((layer) => {
                const lower = [];
                ctx.beginPath();
                for (let k = 0; k < points; k += 1) {
                    const x = k * step;
                    const u = x / w;
                    const envelope = Math.exp(-((u - layer.center) ** 2) / (2 * layer.spread ** 2));
                    const n1 = noise(x * layer.freq + t * layer.speed * 2.4, layer.seed * 17.3);
                    const n2 = noise(x * layer.freq * 2.7 - t * layer.speed * 3.6, layer.seed * 5.1 + 40);
                    const up = h * layer.amp * envelope * (Math.pow(n1, 2.6) * 0.8 + Math.pow(n2, 5) * 0.9);
                    const down = h * layer.amp * 0.42 * envelope
                        * Math.pow(noise(x * layer.freq * 1.6 + t * layer.speed * 1.8, layer.seed * 3.3 + 80), 3);
                    const base = baseAt(x);
                    if (k === 0) {
                        ctx.moveTo(x, base - up);
                    } else {
                        ctx.lineTo(x, base - up);
                    }
                    lower.push(x, base + down);
                    crest[k] = Math.max(crest[k], up);
                }
                for (let i = lower.length - 2; i >= 0; i -= 2) {
                    ctx.lineTo(lower[i], lower[i + 1]);
                }
                ctx.closePath();
                ctx.fillStyle = layer.color;
                ctx.fill();
            });

            ctx.save();
            ctx.setLineDash([2, 5]);
            ctx.strokeStyle = fxColor("white", 0.75);
            ctx.beginPath();
            ctx.moveTo(0, baseAt(0));
            ctx.lineTo(w, baseAt(w));
            ctx.stroke();
            ctx.restore();

            const band = w / bins;
            ctx.fillStyle = fxColor("cream", 0.85);
            for (let b = 0; b < bins; b += 1) {
                let top = 0;
                const from = Math.floor((b * band) / step);
                const to = Math.min(points - 1, Math.ceil(((b + 1) * band) / step));
                for (let k = from; k <= to; k += 1) {
                    top = Math.max(top, crest[k]);
                }
                hold[b] = Math.max(top, hold[b] - dt * h * 0.35);
                ctx.fillRect(b * band + 3, baseAt(b * band + band / 2) - hold[b] - 4, band - 6, 1.5);
            }

            const px = fxMod(t * 0.11, 1) * w;
            const k = Math.min(points - 1, Math.round(px / step));
            const py = baseAt(px) - crest[k];
            ctx.fillStyle = fxColor("ice", 0.5);
            ctx.fillRect(px, 0, 1, h);
            ctx.strokeStyle = fxColor("coral", 0.95);
            ctx.beginPath();
            ctx.arc(px, py, 4.5, 0, FX_TAU);
            ctx.stroke();
            ctx.fillStyle = fxColor("coral", 1);
            ctx.fillRect(px - 1.5, py - 1.5, 3, 3);

            const right = px < w - 120;
            const tx = right ? px + 8 : px - 8;
            const align = right ? "left" : "right";
            fxText(ctx, `λ ${(px / w).toFixed(3)}`, tx, h - 22, fxColor("ice", 0.85), align);
            fxText(ctx, `${(18 + (crest[k] / h) * 42).toFixed(1)} dB`, tx, h - 10, fxColor("cream", 0.9), align);
        }
    };
}

// 02 — radar sweep with fading returns, a contact table and range history.
function fxRadar({ ctx, w, h }, rng, noise) {
    const R = Math.max(28, Math.min(h * 0.4, w * 0.2));
    const cx = R + Math.max(20, w * 0.035);
    const cy = h / 2 + 4;
    const contacts = Array.from({ length: 7 }, (_, index) => ({
        id: `C-${pad(11 + index * 7, 2)}`,
        angle: rng() * FX_TAU,
        drift: (rng() - 0.5) * 0.14,
        range: 0.25 + rng() * 0.65,
        seed: rng() * 100,
        hostile: index === 0 || rng() < 0.12,
        history: [],
        glow: 0,
        x: 0,
        y: 0
    }));
    const tableX = cx + R + 34;
    const tableW = Math.min(200, w - tableX - 16);
    const plotX = tableX + tableW + 22;
    const plotW = w - plotX - 14;
    let lock = 0;
    let lockAt = -100;
    let sampleAt = -100;

    return {
        draw(t, dt) {
            ctx.clearRect(0, 0, w, h);
            const sweep = fxMod(t * 1.3, FX_TAU);

            for (let ring = 1; ring <= 4; ring += 1) {
                ctx.strokeStyle = fxColor("cyan", ring === 4 ? 0.42 : 0.16);
                ctx.beginPath();
                ctx.arc(cx, cy, (R * ring) / 4, 0, FX_TAU);
                ctx.stroke();
            }
            ctx.strokeStyle = fxColor("cyan", 0.14);
            ctx.beginPath();
            ctx.moveTo(cx - R, cy);
            ctx.lineTo(cx + R, cy);
            ctx.moveTo(cx, cy - R);
            ctx.lineTo(cx, cy + R);
            ctx.stroke();
            ctx.strokeStyle = fxColor("ice", 0.5);
            ctx.beginPath();
            for (let degree = 0; degree < 360; degree += 5) {
                const a = (degree * Math.PI) / 180;
                const length = degree % 30 === 0 ? 6 : 3;
                ctx.moveTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R);
                ctx.lineTo(cx + Math.cos(a) * (R + length), cy + Math.sin(a) * (R + length));
            }
            ctx.stroke();

            const slices = 28;
            const span = 1.15;
            for (let i = 0; i < slices; i += 1) {
                const a1 = sweep - (i / slices) * span;
                const a0 = sweep - ((i + 1) / slices) * span;
                ctx.fillStyle = fxColor("cyan", 0.24 * (1 - i / slices) ** 1.7);
                ctx.beginPath();
                ctx.moveTo(cx, cy);
                ctx.arc(cx, cy, R, a0, a1);
                ctx.closePath();
                ctx.fill();
            }
            ctx.strokeStyle = fxColor("ice", 0.9);
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(cx + Math.cos(sweep) * R, cy + Math.sin(sweep) * R);
            ctx.stroke();

            contacts.forEach((contact) => {
                contact.angle = fxMod(contact.angle + contact.drift * dt, FX_TAU);
                contact.range = fxClamp(contact.range + (noise(t * 0.2, contact.seed) - 0.5) * dt * 0.12, 0.12, 0.95);
                const behind = fxMod(sweep - contact.angle, FX_TAU);
                contact.glow = Math.exp(-behind * 1.25);
                contact.x = cx + Math.cos(contact.angle) * contact.range * R;
                contact.y = cy + Math.sin(contact.angle) * contact.range * R;
                const tone = contact.hostile ? "coral" : "ice";
                if (behind < 0.4) {
                    ctx.strokeStyle = fxColor(tone, (0.4 - behind) * 1.5);
                    ctx.beginPath();
                    ctx.arc(contact.x, contact.y, 3 + behind * 26, 0, FX_TAU);
                    ctx.stroke();
                }
                ctx.fillStyle = fxColor(tone, 0.18 + contact.glow * 0.82);
                ctx.beginPath();
                ctx.moveTo(contact.x, contact.y - 3.5);
                ctx.lineTo(contact.x + 3.5, contact.y);
                ctx.lineTo(contact.x, contact.y + 3.5);
                ctx.lineTo(contact.x - 3.5, contact.y);
                ctx.closePath();
                ctx.fill();
            });

            if (t - lockAt > 4.5 || t < lockAt) {
                lock = (lock + 1 + Math.floor(rng() * (contacts.length - 1))) % contacts.length;
                lockAt = t;
            }
            const target = contacts[lock];
            const size = 26 - fxClamp((t - lockAt) / 0.35) * 12;
            ctx.strokeStyle = fxColor("cream", 0.95);
            fxBrackets(ctx, target.x - size / 2, target.y - size / 2, size, size, 4);
            fxText(ctx, target.id, target.x + size / 2 + 4, target.y - size / 2, fxColor("cream", 0.95));
            fxText(ctx, `SWEEP ${pad(Math.round((sweep * 180) / Math.PI), 3)}°`, cx + R + 8, h - 9, fxColor("ice", 0.55));

            if (t - sampleAt > 0.15 || t < sampleAt) {
                sampleAt = t;
                contacts.forEach((contact) => {
                    contact.history.push(contact.range);
                    if (contact.history.length > 90) {
                        contact.history.shift();
                    }
                });
            }

            if (tableW > 120) {
                const rowH = Math.min(17, (h - 34) / (contacts.length + 1));
                const top = Math.max(30, cy - (rowH * (contacts.length + 1)) / 2);
                const headTone = fxColor("ice", 0.5);
                fxText(ctx, "ID", tableX, top, headTone);
                fxText(ctx, "BRG", tableX + 50, top, headTone);
                fxText(ctx, "RNG", tableX + 92, top, headTone);
                fxText(ctx, "SIG", tableX + 134, top, headTone);
                ctx.fillStyle = fxColor("cyan", 0.25);
                ctx.fillRect(tableX, top + rowH * 0.55, tableW, 1);
                contacts.forEach((contact, index) => {
                    const y = top + rowH * (index + 1.2);
                    const active = index === lock;
                    if (active) {
                        ctx.fillStyle = fxColor("cyan", 0.12);
                        ctx.fillRect(tableX - 5, y - rowH / 2, tableW + 5, rowH);
                    }
                    const tone = contact.hostile ? "coral" : active ? "cream" : "ice";
                    fxText(ctx, contact.id, tableX, y, fxColor(tone, active ? 1 : 0.75));
                    fxText(ctx, pad(Math.round((contact.angle * 180) / Math.PI) % 360, 3), tableX + 50, y, fxColor("ice", 0.7));
                    fxText(ctx, contact.range.toFixed(2), tableX + 92, y, fxColor("ice", 0.7));
                    ctx.fillStyle = fxColor(tone, 0.8);
                    ctx.fillRect(tableX + 134, y - 2, Math.max(2, contact.glow * (tableW - 134)), 4);
                });
            }

            if (plotW > 80) {
                const top = 30;
                const bottom = h - 16;
                ctx.strokeStyle = fxColor("cyan", 0.22);
                ctx.strokeRect(plotX + 0.5, top + 0.5, plotW, bottom - top);
                ctx.fillStyle = fxColor("cyan", 0.1);
                for (let g = 1; g < 4; g += 1) {
                    ctx.fillRect(plotX, top + ((bottom - top) * g) / 4, plotW, 1);
                }
                contacts.forEach((contact, index) => {
                    if (contact.history.length < 2) {
                        return;
                    }
                    const active = index === lock;
                    ctx.strokeStyle = fxColor(contact.hostile ? "coral" : active ? "cream" : "cyan", active ? 0.95 : 0.35);
                    ctx.lineWidth = active ? 1.5 : 1;
                    ctx.beginPath();
                    contact.history.forEach((value, i) => {
                        const x = plotX + plotW - (contact.history.length - 1 - i) * (plotW / 89);
                        const y = bottom - value * (bottom - top);
                        if (i === 0) {
                            ctx.moveTo(x, y);
                        } else {
                            ctx.lineTo(x, y);
                        }
                    });
                    ctx.stroke();
                });
                ctx.lineWidth = 1;
                fxText(ctx, "RANGE / TIME", plotX + plotW, top - 10, fxColor("ice", 0.55), "right");
            }
        }
    };
}

// 03 — phosphor oscilloscope: three persistent traces plus a precessing Lissajous figure.
function fxScope({ ctx, w, h }, rng, noise) {
    const box = Math.max(40, Math.min(h - 24, w * 0.28));
    const boxX = w - box - 14;
    const boxY = (h - box) / 2;
    const traceX = 14;
    const traceW = Math.max(40, boxX - traceX - 22);
    const channels = [
        { tone: "ice", amp: 0.17, a: 2 + rng() * 2, b: 6 + rng() * 4, speed: 1.6, row: 0.3, label: "CH1" },
        { tone: "cream", amp: 0.12, a: 4 + rng() * 3, b: 11 + rng() * 5, speed: 2.4, row: 0.56, label: "CH2" },
        { tone: "coral", amp: 0.08, a: 9 + rng() * 4, b: 1.5 + rng(), speed: 3.3, row: 0.8, label: "CH3" }
    ];

    return {
        draw(t) {
            fxFade(ctx, w, h, 0.3);

            channels.forEach((channel, index) => {
                const mid = h * channel.row;
                const burst = 0.6 + 0.4 * Math.sin(t * 0.7 + index * 2);
                ctx.beginPath();
                for (let x = 0; x <= traceW; x += 2) {
                    const u = x / traceW;
                    const value = Math.sin(u * channel.a * FX_TAU + t * channel.speed) * 0.62 * burst
                        + Math.sin(u * channel.b * FX_TAU - t * channel.speed * 1.4) * 0.28
                        + (noise(u * 40 + t * 6, index * 9.1) - 0.5) * 0.45;
                    const y = mid + value * h * channel.amp * 1.6;
                    if (x === 0) {
                        ctx.moveTo(traceX + x, y);
                    } else {
                        ctx.lineTo(traceX + x, y);
                    }
                }
                ctx.strokeStyle = fxColor(channel.tone, 0.16);
                ctx.lineWidth = 4;
                ctx.stroke();
                ctx.strokeStyle = fxColor(channel.tone, 0.95);
                ctx.lineWidth = 1.1;
                ctx.stroke();

                ctx.fillStyle = fxColor(channel.tone, 0.9);
                ctx.beginPath();
                ctx.moveTo(2, mid - 3.5);
                ctx.lineTo(8, mid);
                ctx.lineTo(2, mid + 3.5);
                ctx.fill();
            });
            ctx.lineWidth = 1;

            const ratio = 2 + 0.5 * (1 + Math.sin(t * 0.11));
            const phase = t * 0.9;
            const ox = boxX + box / 2;
            const oy = boxY + box / 2;
            ctx.strokeStyle = fxColor("cyan", 0.35);
            ctx.strokeRect(boxX + 0.5, boxY + 0.5, box, box);
            ctx.strokeStyle = fxColor("cyan", 0.14);
            ctx.beginPath();
            ctx.moveTo(boxX, oy);
            ctx.lineTo(boxX + box, oy);
            ctx.moveTo(ox, boxY);
            ctx.lineTo(ox, boxY + box);
            ctx.stroke();
            ctx.beginPath();
            for (let i = 0; i <= 360; i += 1) {
                const s = (i / 360) * FX_TAU;
                const x = ox + Math.sin(3 * s + phase) * box * 0.42;
                const y = oy + Math.sin(ratio * s) * box * 0.42;
                if (i === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.strokeStyle = fxColor("ice", 0.18);
            ctx.lineWidth = 3.5;
            ctx.stroke();
            ctx.strokeStyle = fxColor("ice", 0.9);
            ctx.lineWidth = 1;
            ctx.stroke();
            const s = fxMod(t * 1.4, FX_TAU);
            ctx.fillStyle = fxColor("coral", 1);
            ctx.fillRect(ox + Math.sin(3 * s + phase) * box * 0.42 - 2, oy + Math.sin(ratio * s) * box * 0.42 - 2, 4, 4);

            ctx.fillStyle = "rgba(5, 16, 19, 0.9)";
            ctx.fillRect(boxX + 1, boxY + 1, 70, 14);
            fxText(ctx, `X:Y 3:${ratio.toFixed(2)}`, boxX + 5, boxY + 8, fxColor("cream", 0.85), "left", 9);
            ctx.fillStyle = "rgba(5, 16, 19, 0.9)";
            ctx.fillRect(traceX, h - 15, Math.min(traceW, 260), 13);
            fxText(ctx, `CH1 2.0V  CH2 0.5V  CH3 TRIG ▲  ${(40 + noise(t * 0.8, 3) * 8).toFixed(2)} Hz`, traceX + 2, h - 8, fxColor("ice", 0.6), "left", 9);
        }
    };
}

// 04 — drone-vision flyover: occluded wireframe terrain with a depth-scanning beam and waypoints.
function fxTerrainScan({ ctx, w, h }, rng, noise) {
    const rows = 28;
    const cols = 72;
    const horizon = h * 0.2;
    const focal = h * 0.85;
    const zNear = 0.9;
    const dz = 0.5;
    const span = (w / (2 * focal)) * zNear * 1.25;
    const xs = new Float32Array(cols);
    const ys = new Float32Array(cols);
    const waypoints = [];
    let serial = 3;

    const elevation = (column, worldRow) => {
        const x = (column / (cols - 1) - 0.5) * 2 * span;
        const value = fbm(noise, x * 0.55 + 40, worldRow * 0.16, 3);
        const e = fxClamp((value - 0.32) * 2.6);
        return e * e * 0.95;
    };

    return {
        draw(t) {
            ctx.clearRect(0, 0, w, h);
            const travel = t * 2.4;
            const base = Math.floor(travel);
            const frac = travel - base;
            while (waypoints.length && waypoints[0].row < base) {
                waypoints.shift();
            }
            while (waypoints.length < 3) {
                const after = waypoints.length ? waypoints[waypoints.length - 1].row : base + 4;
                waypoints.push({ column: Math.floor(cols * (0.25 + rng() * 0.5)), row: after + 6 + Math.floor(rng() * 9), id: `WP-${pad(serial, 2)}` });
                serial += 1;
            }
            const scanRow = 2 + (0.5 + 0.5 * Math.sin(t * 0.8)) * (rows - 6);

            for (let r = rows - 1; r >= 0; r -= 1) {
                const z = zNear + (r + 1 - frac) * dz;
                const scale = focal / z;
                const worldRow = base + r;
                for (let c = 0; c < cols; c += 1) {
                    xs[c] = w / 2 + (c / (cols - 1) - 0.5) * 2 * span * scale;
                    ys[c] = horizon + (1 - elevation(c, worldRow)) * scale;
                }

                ctx.beginPath();
                ctx.moveTo(xs[0], ys[0]);
                for (let c = 1; c < cols; c += 1) {
                    ctx.lineTo(xs[c], ys[c]);
                }
                ctx.lineTo(xs[cols - 1], h + 2);
                ctx.lineTo(xs[0], h + 2);
                ctx.closePath();
                ctx.fillStyle = "#051013";
                ctx.fill();

                const depth = 1 - r / rows;
                const beam = Math.abs(r + 1 - frac - scanRow) < 0.9;
                ctx.beginPath();
                ctx.moveTo(xs[0], ys[0]);
                for (let c = 1; c < cols; c += 1) {
                    ctx.lineTo(xs[c], ys[c]);
                }
                if (beam) {
                    ctx.strokeStyle = fxColor("coral", 0.95);
                    ctx.lineWidth = 1.5;
                } else {
                    ctx.strokeStyle = fxColor(worldRow % 6 === 0 ? "ice" : "cyan", 0.14 + depth * 0.62);
                    ctx.lineWidth = 1;
                }
                ctx.stroke();

                waypoints.forEach((point) => {
                    if (point.row !== worldRow) {
                        return;
                    }
                    const x = xs[point.column];
                    const y = ys[point.column];
                    const fade = 0.35 + depth * 0.65;
                    ctx.lineWidth = 1;
                    ctx.strokeStyle = fxColor("cream", fade);
                    ctx.beginPath();
                    ctx.moveTo(x, y);
                    ctx.lineTo(x, y - 20);
                    ctx.stroke();
                    ctx.fillStyle = fxColor("cream", fade);
                    ctx.beginPath();
                    ctx.moveTo(x, y - 27);
                    ctx.lineTo(x + 4, y - 23);
                    ctx.lineTo(x, y - 19);
                    ctx.lineTo(x - 4, y - 23);
                    ctx.closePath();
                    ctx.fill();
                    fxText(ctx, `${point.id} ${Math.round(z * 120)}M`, x + 7, y - 23, fxColor("cream", fade), "left", 9);
                });
            }
            ctx.lineWidth = 1;

            ctx.save();
            ctx.setLineDash([3, 5]);
            ctx.strokeStyle = fxColor("ice", 0.45);
            ctx.beginPath();
            ctx.moveTo(0, horizon);
            ctx.lineTo(w, horizon);
            ctx.stroke();
            ctx.restore();

            const rx = w / 2;
            const ry = horizon + (h - horizon) * 0.32;
            ctx.strokeStyle = fxColor("ice", 0.8);
            ctx.beginPath();
            ctx.moveTo(rx - 18, ry);
            ctx.lineTo(rx - 6, ry);
            ctx.moveTo(rx + 6, ry);
            ctx.lineTo(rx + 18, ry);
            ctx.moveTo(rx, ry - 12);
            ctx.lineTo(rx, ry - 5);
            ctx.stroke();
            ctx.fillStyle = fxColor("coral", 1);
            ctx.fillRect(rx - 1.5, ry - 1.5, 3, 3);

            fxText(ctx, `ALT ${pad(Math.round(380 + noise(t * 0.3, 2) * 90), 4)}  SPD ${(2.4 * 48).toFixed(0)}  HDG ${pad(Math.round(fxMod(40 + t * 1.5, 360)), 3)}`, w - 10, 10, fxColor("ice", 0.7), "right");
            fxText(ctx, "DEPTH SCAN", w - 10, horizon - 8, fxColor("coral", 0.75), "right", 9);
        }
    };
}

// Colour ramp for the waterfall: deep teal → cyan → ice → cream → coral.
function fxRamp() {
    const stops = [
        [0, 5, 16, 19, 0],
        [0.3, 24, 60, 70, 150],
        [0.55, 60, 170, 186, 220],
        [0.75, 150, 236, 242, 245],
        [0.88, 241, 229, 162, 255],
        [1, 255, 90, 58, 255]
    ];
    const lut = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i += 1) {
        const v = i / 255;
        let s = 0;
        while (s < stops.length - 2 && v > stops[s + 1][0]) {
            s += 1;
        }
        const [p0, ...a] = stops[s];
        const [p1, ...b] = stops[s + 1];
        const k = (v - p0) / (p1 - p0);
        for (let c = 0; c < 4; c += 1) {
            lut[i * 4 + c] = a[c] + (b[c] - a[c]) * k;
        }
    }
    return lut;
}

// 05 — scrolling spectrogram with drifting carriers and a periodic unknown emitter chirp.
function fxWaterfall({ ctx, w, h }, rng, noise) {
    const cell = 3;
    const cols = Math.max(16, Math.floor(w / cell));
    const top = Math.round(h * 0.34);
    const rows = Math.max(8, Math.floor((h - top) / cell));
    const buffer = document.createElement("canvas");
    buffer.width = cols;
    buffer.height = rows;
    const bufferCtx = buffer.getContext("2d");
    const line = bufferCtx.createImageData(cols, 1);
    const values = new Float32Array(cols);
    const lut = fxRamp();
    const carriers = Array.from({ length: 4 }, () => ({
        f: 0.08 + rng() * 0.84,
        drift: (rng() - 0.5) * 0.01,
        width: 0.003 + rng() * 0.008,
        amp: 0.45 + rng() * 0.4,
        seed: rng() * 50
    }));
    let emitter = { start: -100, f0: 0.3, rate: 0.1, next: 0 };
    let rowClock = 0;

    const sample = (t) => {
        const age = t - emitter.start;
        const chirping = age >= 0 && age < 3.2;
        const fc = emitter.f0 + emitter.rate * age;
        for (let c = 0; c < cols; c += 1) {
            const u = c / (cols - 1);
            let v = 0.05 + 0.16 * fbm(noise, u * 18, t * 1.6, 2);
            carriers.forEach((carrier) => {
                const d = u - carrier.f;
                v += carrier.amp * Math.exp(-(d * d) / (2 * carrier.width * carrier.width)) * (0.7 + 0.3 * noise(t * 2.5, carrier.seed));
            });
            if (chirping) {
                const d = u - fc;
                v += 0.95 * Math.exp(-(d * d) / 0.00005);
            }
            v += (noise(u * 90, t * 9) - 0.5) * 0.08;
            values[c] = fxClamp(v);
            const offset = Math.round(values[c] * 255) * 4;
            line.data[c * 4] = lut[offset];
            line.data[c * 4 + 1] = lut[offset + 1];
            line.data[c * 4 + 2] = lut[offset + 2];
            line.data[c * 4 + 3] = lut[offset + 3];
        }
        bufferCtx.drawImage(buffer, 0, 1);
        bufferCtx.putImageData(line, 0, 0);
    };

    return {
        prime(t) {
            emitter.next = t + 2 + rng() * 3;
            for (let i = rows; i > 0; i -= 1) {
                sample(t - i * 0.06);
            }
        },
        draw(t, dt) {
            carriers.forEach((carrier) => {
                carrier.f += carrier.drift * dt;
                if (carrier.f < 0.05 || carrier.f > 0.95) {
                    carrier.drift *= -1;
                    carrier.f = fxClamp(carrier.f, 0.05, 0.95);
                }
            });
            if (t >= emitter.next) {
                emitter = { start: t, f0: 0.08 + rng() * 0.5, rate: 0.06 + rng() * 0.08, next: t + 7 + rng() * 6 };
            }
            rowClock += dt;
            for (let n = 0; rowClock >= 0.06 && n < 4; n += 1) {
                rowClock -= 0.06;
                sample(t);
            }

            ctx.clearRect(0, 0, w, h);
            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(buffer, 0, top, cols * cell, rows * cell);
            ctx.imageSmoothingEnabled = true;

            const plotH = top - 14;
            ctx.beginPath();
            ctx.moveTo(0, top);
            for (let c = 0; c < cols; c += 1) {
                ctx.lineTo(c * cell + cell / 2, top - 2 - values[c] * plotH);
            }
            ctx.lineTo(w, top);
            ctx.closePath();
            ctx.fillStyle = fxColor("cyan", 0.12);
            ctx.fill();
            ctx.beginPath();
            for (let c = 0; c < cols; c += 1) {
                const x = c * cell + cell / 2;
                const y = top - 2 - values[c] * plotH;
                if (c === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.strokeStyle = fxColor("ice", 0.9);
            ctx.stroke();

            ctx.fillStyle = fxColor("cyan", 0.6);
            ctx.fillRect(0, top, w, 1);
            for (let i = 1; i < 10; i += 1) {
                ctx.fillRect((w * i) / 10, top - 4, 1, 4);
            }

            ctx.fillStyle = fxColor("cream", 0.9);
            carriers.forEach((carrier) => {
                const x = carrier.f * w;
                const y = top - 2 - values[Math.round(carrier.f * (cols - 1))] * plotH - 6;
                ctx.beginPath();
                ctx.moveTo(x - 3, y - 4);
                ctx.lineTo(x + 3, y - 4);
                ctx.lineTo(x, y);
                ctx.closePath();
                ctx.fill();
            });

            const age = t - emitter.start;
            if (age >= 0 && age < 4.2) {
                const fc = fxClamp(emitter.f0 + emitter.rate * Math.min(age, 3.2), 0, 1);
                const x = fc * w;
                const blink = Math.sin(t * 14) > -0.3;
                ctx.strokeStyle = fxColor("coral", blink ? 0.95 : 0.4);
                fxBrackets(ctx, x - 10, top + 3, 20, 20, 5);
                const right = x < w - 190;
                const lx = right ? x + 16 : x - 16;
                ctx.fillStyle = "rgba(5, 16, 19, 0.85)";
                ctx.fillRect(right ? lx - 3 : lx - 170, top + 6, 173, 15);
                fxText(ctx, `UNKNOWN EMITTER · ${(0.4 + fc * 2).toFixed(2)} GHZ`, lx, top + 14, fxColor("coral", 0.95), right ? "left" : "right", 9);
            }

            ctx.fillStyle = "rgba(5, 16, 19, 0.82)";
            ctx.fillRect(0, h - 13, w, 13);
            for (let i = 0; i <= 5; i += 1) {
                const x = (w * i) / 5;
                fxText(ctx, `${(0.4 + i * 0.4).toFixed(1)}`, i === 0 ? 4 : i === 5 ? w - 4 : x, h - 6, fxColor("ice", 0.55), i === 0 ? "left" : i === 5 ? "right" : "center", 9);
            }
        }
    };
}

// 06 — tactical map: moving units with trails, proximity links, base pings and a roaming lock.
function fxTracking({ ctx, w, h }, rng, noise) {
    const units = Array.from({ length: 6 }, (_, index) => ({
        id: index === 5 ? "UNK-??" : `UNIT-${pad(4 + index * 13, 2)}`,
        seed: rng() * 200,
        hostile: index === 5,
        speed: 0.05 + rng() * 0.05,
        trail: [],
        echo: 0,
        x: 0,
        y: 0,
        heading: 0
    }));
    // Each unit patrols around its own home column so the contacts stay spread out.
    const columns = units.map((_, index) => index).sort(() => rng() - 0.5);
    units.forEach((unit, index) => {
        unit.homeX = 0.1 + (0.8 * (columns[index] + 0.5)) / units.length;
        unit.homeY = 0.3 + rng() * 0.4;
    });
    const base = { x: w * 0.5, y: h * 0.56 };
    const reach = Math.hypot(w, h) * 0.6;
    let lock = 0;
    let lockAt = -100;
    let trailClock = 0;

    const position = (unit, t) => {
        const nx = noise(unit.seed, t * unit.speed) - 0.5;
        const ny = noise(unit.seed + 50, t * unit.speed + 9) - 0.5;
        return {
            x: w * fxClamp(unit.homeX + nx * 0.3, 0.05, 0.95),
            // Keep clear of the HTML effect tag pinned to the top-left corner.
            y: Math.max(Math.min(34, h * 0.3), h * fxClamp(unit.homeY + ny * 0.9, 0.12, 0.86))
        };
    };

    return {
        draw(t, dt) {
            ctx.clearRect(0, 0, w, h);
            ctx.fillStyle = fxColor("cyan", 0.22);
            for (let y = 12; y < h; y += 20) {
                for (let x = 12; x < w; x += 20) {
                    ctx.fillRect(x, y, 1, 1);
                }
            }
            for (let x = 80; x < w - 30; x += 80) {
                ctx.fillStyle = fxColor("cyan", 0.4);
                ctx.fillRect(x, h - 4, 1, 4);
                fxText(ctx, pad(x, 4), x + 3, h - 8, fxColor("ice", 0.35), "left", 8);
            }

            const pingPeriod = 3.2;
            const pingAge = fxMod(t, pingPeriod) / pingPeriod;
            const pingR = pingAge * reach;
            ctx.strokeStyle = fxColor("cyan", 0.55 * (1 - pingAge));
            ctx.beginPath();
            ctx.arc(base.x, base.y, pingR, 0, FX_TAU);
            ctx.stroke();
            ctx.strokeStyle = fxColor("ice", 0.8);
            ctx.strokeRect(base.x - 4, base.y - 4, 8, 8);
            fxText(ctx, "BASE", base.x + 8, base.y + 9, fxColor("ice", 0.5), "left", 8);

            trailClock += dt;
            const sampleTrail = trailClock > 0.12;
            if (sampleTrail) {
                trailClock = 0;
            }
            units.forEach((unit) => {
                const p = position(unit, t);
                const ahead = position(unit, t + 0.3);
                unit.x = p.x;
                unit.y = p.y;
                unit.heading = Math.atan2(ahead.y - p.y, ahead.x - p.x);
                if (sampleTrail) {
                    unit.trail.push(p);
                    if (unit.trail.length > 30) {
                        unit.trail.shift();
                    }
                }
                const gap = Math.abs(Math.hypot(unit.x - base.x, unit.y - base.y) - pingR);
                unit.echo = gap < 8 ? 1 : Math.max(0, unit.echo - dt * 2);
            });

            ctx.save();
            ctx.setLineDash([3, 4]);
            for (let i = 0; i < units.length; i += 1) {
                for (let j = i + 1; j < units.length; j += 1) {
                    const a = units[i];
                    const b = units[j];
                    const d = Math.hypot(a.x - b.x, a.y - b.y);
                    if (d < w * 0.22) {
                        ctx.strokeStyle = fxColor(a.hostile || b.hostile ? "coral" : "cyan", 0.32);
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.stroke();
                        fxText(ctx, (d / 10).toFixed(1), (a.x + b.x) / 2 + 3, (a.y + b.y) / 2 - 5, fxColor("ice", 0.45), "left", 8);
                    }
                }
            }
            ctx.restore();

            units.forEach((unit) => {
                const tone = unit.hostile ? "coral" : "ice";
                unit.trail.forEach((point, i) => {
                    ctx.fillStyle = fxColor(tone, (i / unit.trail.length) * 0.6);
                    ctx.fillRect(point.x - 0.75, point.y - 0.75, 1.5, 1.5);
                });
                ctx.save();
                ctx.translate(unit.x, unit.y);
                ctx.rotate(unit.heading);
                ctx.beginPath();
                if (unit.hostile) {
                    ctx.moveTo(5, 0);
                    ctx.lineTo(0, -5);
                    ctx.lineTo(-5, 0);
                    ctx.lineTo(0, 5);
                    ctx.fillStyle = fxColor("coral", 0.55 + 0.45 * Math.sin(t * 6));
                } else {
                    ctx.moveTo(6, 0);
                    ctx.lineTo(-4, -4);
                    ctx.lineTo(-2, 0);
                    ctx.lineTo(-4, 4);
                    ctx.fillStyle = fxColor("ice", 0.95);
                }
                ctx.closePath();
                ctx.fill();
                ctx.restore();
                if (unit.echo > 0) {
                    ctx.strokeStyle = fxColor(tone, unit.echo * 0.7);
                    ctx.beginPath();
                    ctx.arc(unit.x, unit.y, 8 + (1 - unit.echo) * 10, 0, FX_TAU);
                    ctx.stroke();
                }
            });

            if (t - lockAt > 4 || t < lockAt) {
                lock = (lock + 1) % units.length;
                lockAt = t;
            }
            const target = units[lock];
            const size = 32 - fxClamp((t - lockAt) / 0.35) * 12;
            ctx.strokeStyle = fxColor("cream", 0.95);
            fxBrackets(ctx, target.x - size / 2, target.y - size / 2, size, size, 5);
            const right = target.x < w - 170;
            const lx = right ? target.x + 30 : target.x - 30 - 132;
            const ly = fxClamp(target.y - 34, 26, h - 52);
            ctx.strokeStyle = fxColor("cream", 0.5);
            ctx.beginPath();
            ctx.moveTo(target.x + (right ? size / 2 : -size / 2), target.y);
            ctx.lineTo(right ? lx : lx + 132, ly + 18);
            ctx.stroke();
            fxPlate(ctx, lx, ly, 132, 36);
            fxText(ctx, `LOCK ${target.id}`, lx + 6, ly + 10, fxColor(target.hostile ? "coral" : "cream", 0.95), "left", 9);
            fxText(ctx, `X ${pad(Math.round(target.x), 4)}  Y ${pad(Math.round(target.y), 4)}`, lx + 6, ly + 25, fxColor("ice", 0.75), "left", 9);
            fxText(ctx, `${pad(Math.round(fxMod((target.heading * 180) / Math.PI, 360)), 3)}°`, lx + 126, ly + 25, fxColor("ice", 0.75), "right", 9);

            // Greedy label placement: try a few slots around each contact, skip any that collide.
            const placed = [
                { x: lx, y: ly, w: 132, h: 36 },
                { x: 0, y: 0, w: 200, h: 26 },
                { x: base.x - 6, y: base.y - 6, w: 42, h: 20 }
            ];
            const collides = (box) => placed.some((other) => box.x < other.x + other.w && box.x + box.w > other.x && box.y < other.y + other.h && box.y + box.h > other.y);
            ctx.font = `9px ${FX_FONT}`;
            units.slice().sort((a, b) => a.x - b.x).forEach((unit) => {
                const labelW = ctx.measureText(unit.id).width + 2;
                const slots = [[8, -8], [8, 9], [-8 - labelW, -8], [-8 - labelW, 9], [8, -20], [8, 21]];
                for (const [ox, oy] of slots) {
                    const box = { x: unit.x + ox, y: unit.y + oy - 6, w: labelW, h: 12 };
                    if (box.x < 2 || box.x + box.w > w - 2 || box.y < 2 || box.y + box.h > h - 16 || collides(box)) {
                        continue;
                    }
                    placed.push(box);
                    fxText(ctx, unit.id, box.x, box.y + 6, fxColor(unit.hostile ? "coral" : "ice", 0.6), "left", 9);
                    return;
                }
            });
        }
    };
}

// 07 — four-channel vitals telemetry: pulse, smooth, stepped and bar traces with live readouts.
function fxTelemetry({ ctx, w, h }, rng, noise) {
    const header = 24;
    const labelW = 44;
    const readW = Math.min(100, w * 0.17);
    const plotX = labelW;
    const plotW = Math.max(40, w - labelW - readW - 10);
    const samples = Math.max(20, Math.floor(plotW / 3));
    const lanes = [
        { key: "PWR", unit: "KW", tone: "ice", kind: "pulse", scale: 4.8, digits: 2 },
        { key: "THR", unit: "%", tone: "cyan", kind: "smooth", scale: 100, digits: 1 },
        { key: "SYN", unit: "HZ", tone: "cream", kind: "step", scale: 60, digits: 0 },
        { key: "FLX", unit: "GB/S", tone: "cyan", kind: "bars", scale: 9.6, digits: 1 }
    ].map((lane) => ({ ...lane, data: new Float32Array(samples), level: 0.5, stepAt: -100 }));
    let clock = 0;

    const value = (lane, t) => {
        if (lane.kind === "pulse") {
            const phase = fxMod(t * 1.15, 1);
            let v = 0.3 + (noise(t * 3, 4) - 0.5) * 0.06;
            if (phase < 0.04) {
                v += (phase / 0.04) * 0.62;
            } else if (phase < 0.08) {
                v += 0.62 - ((phase - 0.04) / 0.04) * 0.86;
            } else if (phase < 0.11) {
                v += -0.24 + ((phase - 0.08) / 0.03) * 0.24;
            } else if (phase > 0.3 && phase < 0.42) {
                v += Math.sin(((phase - 0.3) / 0.12) * Math.PI) * 0.12;
            }
            return fxClamp(v);
        }
        if (lane.kind === "smooth") {
            return fxClamp(0.1 + 1.4 * (fbm(noise, t * 0.35, 11, 3) - 0.25));
        }
        if (lane.kind === "step") {
            if (t - lane.stepAt > 0.5 + noise(t, 7) * 0.9 || t < lane.stepAt) {
                lane.level = Math.round((0.15 + rng() * 0.75) * 5) / 5;
                lane.stepAt = t;
            }
            return lane.level;
        }
        return fxClamp(Math.pow(noise(t * 2.2, 31), 2.2) * 1.35);
    };

    return {
        prime(t) {
            for (let i = 0; i < samples; i += 1) {
                const tt = t - (samples - i) * 0.05;
                lanes.forEach((lane) => {
                    lane.data[i] = value(lane, tt);
                });
            }
        },
        draw(t, dt) {
            clock += dt;
            for (let n = 0; clock >= 0.05 && n < 6; n += 1) {
                clock -= 0.05;
                lanes.forEach((lane) => {
                    lane.data.copyWithin(0, 1);
                    lane.data[samples - 1] = value(lane, t);
                });
            }

            ctx.clearRect(0, 0, w, h);
            const laneH = (h - header) / lanes.length;
            fxText(ctx, `TELEMETRY · 4 CH · 20 HZ   T+${(t % 1000).toFixed(1)}`, w - 10, 11, fxColor("ice", 0.55), "right", 9);

            lanes.forEach((lane, index) => {
                const top = header + index * laneH;
                const bottom = top + laneH;
                const yOf = (v) => bottom - 4 - v * (laneH - 10);
                const current = lane.data[samples - 1];
                const hot = current > 0.8;

                ctx.fillStyle = fxColor("cyan", 0.16);
                for (let x = 0; x < w; x += 6) {
                    ctx.fillRect(x, top, 3, 1);
                }
                fxText(ctx, lane.key, 8, top + laneH / 2, fxColor("ice", 0.7), "left", 10);

                ctx.fillStyle = fxColor("coral", 0.28);
                const limit = yOf(0.8);
                for (let x = plotX; x < plotX + plotW; x += 8) {
                    ctx.fillRect(x, limit, 4, 1);
                }

                const stepX = plotW / (samples - 1);
                if (lane.kind === "bars") {
                    for (let i = 0; i < samples; i += 1) {
                        const v = lane.data[i];
                        ctx.fillStyle = fxColor(v > 0.8 ? "coral" : lane.tone, i === samples - 1 ? 1 : 0.55);
                        ctx.fillRect(plotX + i * stepX, yOf(v), Math.max(1, stepX - 1), bottom - 4 - yOf(v));
                    }
                } else {
                    ctx.beginPath();
                    for (let i = 0; i < samples; i += 1) {
                        const x = plotX + i * stepX;
                        const y = yOf(lane.data[i]);
                        if (i === 0) {
                            ctx.moveTo(x, y);
                        } else if (lane.kind === "step") {
                            ctx.lineTo(x, yOf(lane.data[i - 1]));
                            ctx.lineTo(x, y);
                        } else {
                            ctx.lineTo(x, y);
                        }
                    }
                    ctx.strokeStyle = fxColor(lane.tone, 0.18);
                    ctx.lineWidth = 3;
                    ctx.stroke();
                    ctx.strokeStyle = fxColor(lane.tone, 0.95);
                    ctx.lineWidth = 1;
                    ctx.stroke();
                    ctx.fillStyle = fxColor(hot ? "coral" : lane.tone, 1);
                    ctx.fillRect(plotX + plotW - 2, yOf(current) - 2, 4, 4);
                }

                const readout = (current * lane.scale).toFixed(lane.digits);
                fxText(ctx, readout, w - 38, top + laneH / 2, fxColor(hot ? "coral" : "white", 0.95), "right", 14);
                fxText(ctx, lane.unit, w - 8, top + laneH / 2 + 1, fxColor("ice", 0.5), "right", 9);
                if (hot) {
                    fxText(ctx, "▲", plotX + plotW + 8, top + laneH / 2, fxColor("coral", 0.95), "left", 9);
                }
            });

            ctx.fillStyle = fxColor("ice", 0.35);
            ctx.fillRect(plotX + plotW, header, 1, h - header);
        }
    };
}

// 08 — weather flow field: particles advected by noise plus a wandering vortex cell.
function fxFlow({ canvas, ctx, w, h }, rng, noise) {
    // Trails live on their own layer so the overlay (rings, label) never smears.
    const ratio = canvas.width / w;
    const trail = document.createElement("canvas");
    trail.width = canvas.width;
    trail.height = canvas.height;
    const trailCtx = trail.getContext("2d");
    trailCtx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const count = Math.round(fxClamp((w * h) / 240, 180, 640));
    const spawn = (particle) => {
        particle.x = rng() * w;
        particle.y = rng() * h;
        particle.age = 0;
        particle.life = 40 + rng() * 80;
        particle.tone = rng() < 0.12 ? 1 : 0;
        return particle;
    };
    const particles = Array.from({ length: count }, () => spawn({}));

    return {
        draw(t, dt) {
            fxFade(trailCtx, w, h, 0.085);
            const cx = w * (0.5 + 0.3 * Math.sin(t * 0.06));
            const cy = h * (0.5 + 0.22 * Math.cos(t * 0.083));
            const step = fxClamp(dt, 0.016, 0.08) * 54;
            const paths = [new Path2D(), new Path2D(), new Path2D()];

            particles.forEach((particle) => {
                const angle = noise(particle.x * 0.0065 + 20, particle.y * 0.0065 + t * 0.04) * FX_TAU * 1.6;
                let vx = Math.cos(angle) * 0.9 + 0.55;
                let vy = Math.sin(angle) * 0.6;
                const dx = particle.x - cx;
                const dy = particle.y - cy;
                const d2 = dx * dx + dy * dy;
                const swirl = 2600 / (d2 + 1600);
                vx += -dy * swirl * 0.05 - dx * swirl * 0.004;
                vy += dx * swirl * 0.05 - dy * swirl * 0.004;
                const nx = particle.x + vx * step;
                const ny = particle.y + vy * step;
                const path = d2 < 3600 ? paths[2] : paths[particle.tone];
                path.moveTo(particle.x, particle.y);
                path.lineTo(nx, ny);
                particle.x = nx;
                particle.y = ny;
                particle.age += 1;
                if (particle.age > particle.life || nx < -4 || nx > w + 4 || ny < -4 || ny > h + 4) {
                    spawn(particle);
                }
            });

            trailCtx.lineWidth = 1;
            trailCtx.strokeStyle = fxColor("ice", 0.55);
            trailCtx.stroke(paths[0]);
            trailCtx.strokeStyle = fxColor("cream", 0.75);
            trailCtx.stroke(paths[1]);
            trailCtx.strokeStyle = fxColor("coral", 0.9);
            trailCtx.stroke(paths[2]);

            ctx.clearRect(0, 0, w, h);
            ctx.drawImage(trail, 0, 0, w, h);

            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate(t * 0.8);
            ctx.setLineDash([4, 6]);
            ctx.strokeStyle = fxColor("cream", 0.5);
            ctx.beginPath();
            ctx.arc(0, 0, 26, 0, FX_TAU);
            ctx.stroke();
            ctx.rotate(-t * 1.9);
            ctx.setLineDash([2, 10]);
            ctx.beginPath();
            ctx.arc(0, 0, 44, 0, FX_TAU);
            ctx.stroke();
            ctx.restore();

            const right = cx < w - 210;
            const lx = right ? cx + 56 : cx - 56 - 146;
            const ly = fxClamp(cy - 18, 26, h - 40);
            ctx.strokeStyle = fxColor("cream", 0.45);
            ctx.beginPath();
            ctx.moveTo(cx + (right ? 44 : -44), cy);
            ctx.lineTo(right ? lx : lx + 146, ly + 16);
            ctx.stroke();
            fxPlate(ctx, lx, ly, 146, 32);
            fxText(ctx, "CELL 02 · VORTEX", lx + 6, ly + 9, fxColor("coral", 0.95), "left", 9);
            fxText(ctx, `${(12 + 6 * noise(t * 0.5, 3)).toFixed(1)} KN · ${Math.round(996 + 10 * noise(t * 0.3, 9))} HPA`, lx + 6, ly + 23, fxColor("ice", 0.8), "left", 9);
        }
    };
}

/* ---------- user-feed effects (small strip) ---------- */

// Voice activity envelope shared by the small feeds: bursts of "speech" with pauses.
function fxTalk(noise, t, seed) {
    return 0.25 + 0.75 * fxClamp((noise(t * 0.85, seed) - 0.28) * 2.2);
}

function waveBars({ ctx, w, h }, rng, noise) {
    const gap = 3;
    const count = Math.floor(w / gap);
    return {
        draw(t) {
            ctx.clearRect(0, 0, w, h);
            const mid = h / 2;
            const talk = fxTalk(noise, t, 3);
            const lengths = [];
            for (let i = 0; i < count; i += 1) {
                const u = i / Math.max(count - 1, 1);
                const envelope = Math.pow(Math.sin(Math.PI * u), 0.8);
                lengths.push(Math.max(1, (0.06 + Math.pow(noise(i * 0.35 + t * 4.2, 7.7), 1.6) * talk) * envelope * h * 0.95));
            }
            const ranked = lengths.map((length, index) => [length, index]).sort((a, b) => b[0] - a[0]);
            const hot = new Set([ranked[0][1], ranked[1] ? ranked[1][1] : -1]);
            lengths.forEach((length, i) => {
                ctx.fillStyle = hot.has(i) ? fxColor("coral", 0.95) : fxColor("white", 0.78);
                ctx.fillRect(i * gap, mid - length / 2, 1, length);
            });
            ctx.fillStyle = fxColor("cyan", 0.5);
            for (let x = 0; x < w; x += 4) {
                ctx.fillRect(x, mid, 1, 1);
            }
        }
    };
}

function waveScope({ ctx, w, h }, rng, noise) {
    return {
        draw(t) {
            fxFade(ctx, w, h, 0.28);
            const mid = h / 2;
            const talk = fxTalk(noise, t, 5);
            ctx.beginPath();
            for (let x = 0; x <= w; x += 1.5) {
                const u = x / w;
                const envelope = Math.pow(Math.sin(Math.PI * u), 1.2);
                const v = (Math.sin(u * 22 + t * 7) * 0.5 + Math.sin(u * 51 - t * 11) * 0.3 + (noise(u * 30 + t * 5, 2) - 0.5) * 0.9) * envelope * talk;
                const y = mid + v * h * 0.42;
                if (x === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.strokeStyle = fxColor("ice", 0.16);
            ctx.lineWidth = 3;
            ctx.stroke();
            ctx.strokeStyle = fxColor("ice", 0.95);
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = fxColor("coral", 0.9);
            ctx.fillRect(fxMod(t * 0.35, 1) * w, mid - 0.5, 6, 1);
        }
    };
}

function wavePulse({ ctx, w, h }, rng, noise) {
    const length = Math.max(10, Math.ceil(w));
    const data = new Float32Array(length);
    const speed = w / 2.6;
    let head = 0;
    let carry = 0;
    const ecg = (t) => {
        const phase = fxMod(t * 1.2, 1);
        let v = (noise(t * 4, 2) - 0.5) * 0.06;
        if (phase > 0.08 && phase < 0.13) {
            v += Math.sin(((phase - 0.08) / 0.05) * Math.PI) * 0.12;
        } else if (phase > 0.18 && phase < 0.2) {
            v -= ((phase - 0.18) / 0.02) * 0.15;
        } else if (phase >= 0.2 && phase < 0.23) {
            v += -0.15 + ((phase - 0.2) / 0.03) * 1.1;
        } else if (phase >= 0.23 && phase < 0.26) {
            v += 0.95 - ((phase - 0.23) / 0.03) * 1.25;
        } else if (phase >= 0.26 && phase < 0.29) {
            v += -0.3 + ((phase - 0.26) / 0.03) * 0.3;
        } else if (phase > 0.42 && phase < 0.56) {
            v += Math.sin(((phase - 0.42) / 0.14) * Math.PI) * 0.22;
        }
        return v;
    };
    return {
        draw(t, dt) {
            carry += speed * dt;
            const steps = Math.min(length, Math.floor(carry));
            carry -= steps;
            for (let i = 0; i < steps; i += 1) {
                head = (head + 1) % length;
                data[head] = ecg(t - (steps - 1 - i) / speed);
            }

            ctx.clearRect(0, 0, w, h);
            const mid = h * 0.6;
            ctx.beginPath();
            let pen = false;
            for (let x = 0; x < length; x += 1) {
                const ahead = fxMod(x - head, length);
                if (ahead > 0 && ahead < 12) {
                    pen = false;
                    continue;
                }
                const y = mid - data[x] * h * 0.48;
                if (pen) {
                    ctx.lineTo(x, y);
                } else {
                    ctx.moveTo(x, y);
                    pen = true;
                }
            }
            ctx.strokeStyle = fxColor("ice", 0.9);
            ctx.stroke();
            const spike = data[head] > 0.4;
            ctx.fillStyle = fxColor(spike ? "coral" : "ice", 1);
            ctx.fillRect(head - 1.5, mid - data[head] * h * 0.48 - 1.5, 3, 3);
            fxText(ctx, `${Math.round(72 + noise(t * 0.2, 6) * 6)} BPM`, w - 2, 7, fxColor("ice", 0.55), "right", 9);
        }
    };
}

function waveMatrix({ ctx, w, h }, rng, noise) {
    const pitch = 5;
    const cols = Math.max(4, Math.floor(w / pitch));
    const rows = Math.max(4, Math.floor(h / pitch));
    const centre = (rows - 1) / 2;
    const peaks = new Float32Array(cols);
    const ox = (w - cols * pitch) / 2 + pitch / 2;
    const oy = (h - rows * pitch) / 2 + pitch / 2;
    return {
        draw(t, dt) {
            ctx.clearRect(0, 0, w, h);
            const talk = fxTalk(noise, t, 8);
            for (let c = 0; c < cols; c += 1) {
                const u = c / (cols - 1);
                const level = (0.08 + Math.pow(noise(c * 0.45 + t * 3.5, 1.3), 1.4) * talk) * Math.pow(Math.sin(Math.PI * u), 0.7) * (centre + 0.5);
                peaks[c] = Math.max(level, peaks[c] - dt * 6);
                for (let r = 0; r < rows; r += 1) {
                    const d = Math.abs(r - centre);
                    const lit = d <= level;
                    ctx.fillStyle = lit ? fxColor(d > level - 1 ? "ice" : "cyan", lit ? 0.9 : 0.1) : fxColor("cyan", 0.1);
                    ctx.fillRect(ox + c * pitch - 1, oy + r * pitch - 1, 2, 2);
                }
                const peak = Math.min(centre, Math.round(peaks[c] + 0.5));
                if (peak > 0.5) {
                    ctx.fillStyle = fxColor("coral", 0.95);
                    ctx.fillRect(ox + c * pitch - 1, oy + (centre - peak) * pitch - 1, 2, 2);
                    ctx.fillRect(ox + c * pitch - 1, oy + (centre + peak) * pitch - 1, 2, 2);
                }
            }
        }
    };
}

function waveRadial({ ctx, w, h }, rng, noise) {
    return {
        draw(t) {
            ctx.clearRect(0, 0, w, h);
            const cx = w / 2;
            const cy = h / 2;
            const r0 = h * 0.2;
            const talk = fxTalk(noise, t, 6);

            for (let x = 1; x < w; x += 3) {
                const d = Math.abs(x - cx);
                if (d < r0 + h * 0.24) {
                    continue;
                }
                const fall = Math.pow(1 - d / (w / 2), 1.4);
                const length = Math.max(1, Math.pow(noise(x * 0.3 - t * 6, 4), 1.5) * h * 0.55 * fall * talk);
                ctx.fillStyle = fxColor("white", 0.55);
                ctx.fillRect(x, cy - length / 2, 1, length);
            }

            ctx.beginPath();
            const bars = 40;
            for (let i = 0; i < bars; i += 1) {
                const a = (i / bars) * FX_TAU + t * 0.4;
                const length = 1.5 + Math.pow(noise(i * 0.6 + t * 3, 2), 1.5) * h * 0.2 * talk;
                ctx.moveTo(cx + Math.cos(a) * (r0 + 2), cy + Math.sin(a) * (r0 + 2));
                ctx.lineTo(cx + Math.cos(a) * (r0 + 2 + length), cy + Math.sin(a) * (r0 + 2 + length));
            }
            ctx.strokeStyle = fxColor("ice", 0.85);
            ctx.stroke();

            ctx.strokeStyle = fxColor("ice", 0.9);
            ctx.beginPath();
            ctx.arc(cx, cy, r0, 0, FX_TAU);
            ctx.stroke();
            ctx.strokeStyle = fxColor("coral", 0.95);
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(cx, cy, r0 - 3.5, t * 1.6, t * 1.6 + 1.1);
            ctx.stroke();
            ctx.lineWidth = 1;
            ctx.fillStyle = fxColor("cream", 0.95);
            ctx.fillRect(cx - 1.5, cy - 1.5, 3, 3);
        }
    };
}

function wavePackets({ ctx, w, h }, rng, noise) {
    const lanes = [h * 0.3, h * 0.52, h * 0.74];
    const gate = w * 0.62;
    const packets = [];
    let received = 0;
    const spawn = (x) => {
        const lane = Math.floor(rng() * lanes.length);
        packets.push({ x, lane, length: 2 + rng() * 12, speed: 24 + lane * 10 + rng() * 14, hot: rng() < 0.12, hit: 0 });
    };
    for (let x = 0; x < w; x += 8) {
        spawn(x + rng() * 6);
    }
    return {
        draw(t, dt) {
            ctx.clearRect(0, 0, w, h);
            ctx.fillStyle = fxColor("cyan", 0.25);
            lanes.forEach((y) => {
                for (let x = 0; x < w; x += 4) {
                    ctx.fillRect(x, y, 1, 1);
                }
            });
            ctx.fillStyle = fxColor("ice", 0.6);
            ctx.fillRect(gate, 8, 1, h - 12);
            ctx.fillRect(gate - 3, 8, 7, 1);
            ctx.fillRect(gate - 3, h - 5, 7, 1);

            for (let i = packets.length - 1; i >= 0; i -= 1) {
                const packet = packets[i];
                const before = packet.x;
                packet.x -= packet.speed * dt;
                if (before >= gate && packet.x < gate) {
                    packet.hit = 1;
                    received += 1;
                }
                packet.hit = Math.max(0, packet.hit - dt * 2.5);
                if (packet.x + packet.length < 0) {
                    packets.splice(i, 1);
                    continue;
                }
                ctx.fillStyle = packet.hot
                    ? fxColor("coral", 0.95)
                    : fxColor(packet.hit > 0 ? "ice" : "cyan", packet.hit > 0 ? 0.95 : 0.5);
                ctx.fillRect(packet.x, lanes[packet.lane] - 3, packet.length, 6);
            }
            while (packets.length < w / 7) {
                spawn(w + rng() * 24);
            }
            fxText(ctx, `RX ${pad(received % 10000, 4)}`, 1, 5, fxColor("ice", 0.55), "left", 8);
        }
    };
}

const SPECTRUM_FX = [
    { id: "strata", label: "SPECTRAL STRATA", create: fxStrata },
    { id: "radar", label: "ORBITAL SWEEP", create: fxRadar, warm: 110 },
    { id: "scope", label: "PHOSPHOR SCOPE", create: fxScope, warm: 8 },
    { id: "terrain", label: "TERRAIN SCAN", create: fxTerrainScan },
    { id: "waterfall", label: "SIGNAL WATERFALL", create: fxWaterfall },
    { id: "tracking", label: "UNIT TRACKING", create: fxTracking, warm: 70 },
    { id: "telemetry", label: "VITALS TELEMETRY", create: fxTelemetry },
    { id: "flow", label: "WIND FIELD", create: fxFlow, warm: 45 }
];

const WAVE_FX = [
    { id: "bars", label: "VOICE BARS", create: waveBars },
    { id: "scope", label: "SCOPE TRACE", create: waveScope, warm: 6 },
    { id: "pulse", label: "PULSE MONITOR", create: wavePulse, warm: 70 },
    { id: "matrix", label: "LED MATRIX", create: waveMatrix },
    { id: "radial", label: "RADIAL VOICE", create: waveRadial },
    { id: "packets", label: "DATA STREAM", create: wavePackets }
];

/* ---------- slot host ---------- */

function readFxStore() {
    try {
        return JSON.parse(window.localStorage.getItem(FX_STORE_KEY) || "{}") || {};
    } catch {
        return {};
    }
}

function writeFxStore(slot, id) {
    try {
        const stored = readFxStore();
        stored[slot] = id;
        window.localStorage.setItem(FX_STORE_KEY, JSON.stringify(stored));
    } catch {
        // Storage unavailable: the "don't repeat last time" rule just doesn't apply.
    }
}

function pickFx(slot, library, forced) {
    const pinned = library.findIndex((effect) => effect.id === forced);
    if (pinned >= 0) {
        return pinned;
    }
    const previous = library.findIndex((effect) => effect.id === readFxStore()[slot]);
    let index = Math.floor(Math.random() * library.length);
    if (library.length > 1 && index === previous) {
        index = (index + 1 + Math.floor(Math.random() * (library.length - 1))) % library.length;
    }
    return index;
}

function createFxSlot(canvas, library, options) {
    let index = pickFx(options.key, library, options.forced);
    let state = null;
    let instance = null;
    let builtW = 0;
    let builtH = 0;
    let last = 0;

    const now = () => last || performance.now() / 1000 + 100;

    const render = (time, dt) => {
        if (!instance) {
            return;
        }
        state.ctx.save();
        instance.draw(time, dt);
        state.ctx.restore();
    };

    const build = () => {
        const effect = library[index];
        writeFxStore(options.key, effect.id);
        if (options.onChange) {
            options.onChange(effect, index, library.length);
        }
        if (!state || state.w < 8 || state.h < 8) {
            instance = null;
            return;
        }
        builtW = state.w;
        builtH = state.h;
        state.ctx.clearRect(0, 0, state.w, state.h);
        instance = effect.create(state, fxRandom((Math.random() * 4294967296) >>> 0), createNoise(1 + Math.floor(Math.random() * 99999)));
        const time = now();
        if (instance.prime) {
            instance.prime(time);
        }
        for (let k = effect.warm || 0; k > 0; k -= 1) {
            render(time - k * 0.04, 0.04);
        }
        render(time, 0.04);
    };

    trackCanvas(canvas, (current) => {
        state = current;
        if (instance && builtW === current.w && builtH === current.h) {
            render(now(), 0.04);
            return;
        }
        build();
    });

    return {
        draw(time) {
            const dt = last ? fxClamp(time - last, 0.001, 0.1) : 0.04;
            last = time;
            render(time, dt);
        },
        next() {
            index = (index + 1) % library.length;
            build();
        }
    };
}

function setupVisuals() {
    const params = new URLSearchParams(window.location.search);
    const slots = [];
    let rafId = 0;
    let lastFrame = 0;

    const terrainCanvas = document.getElementById("stage-terrain");
    if (terrainCanvas) {
        let timer = 0;
        trackCanvas(terrainCanvas, (state) => {
            window.clearTimeout(timer);
            timer = window.setTimeout(() => drawTerrain(state), 90);
        });
    }

    const bindCycle = (trigger, slot) => {
        trigger.setAttribute("role", "button");
        trigger.tabIndex = 0;
        const cycle = () => {
            slot.next();
            trigger.classList.remove("is-switching");
            void trigger.offsetWidth;
            trigger.classList.add("is-switching");
        };
        trigger.addEventListener("click", cycle);
        trigger.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                cycle();
            }
        });
        trigger.addEventListener("animationend", () => trigger.classList.remove("is-switching"));
    };

    const spectrumCanvas = document.getElementById("spectrum");
    if (spectrumCanvas) {
        const frame = spectrumCanvas.closest(".dp-spectrum") || spectrumCanvas;
        const tag = document.getElementById("spectrum-fx");
        const slot = createFxSlot(spectrumCanvas, SPECTRUM_FX, {
            key: "spectrum",
            forced: params.get("fx"),
            onChange: (effect, index, total) => {
                if (tag) {
                    tag.textContent = `FX ${pad(index + 1, 2)}/${pad(total, 2)} · ${effect.label}`;
                }
                frame.setAttribute("aria-label", `Signal visualization: ${effect.label}. Activate to switch.`);
            }
        });
        slots.push(slot);
        bindCycle(frame, slot);
    }

    const waveCanvas = document.getElementById("user-wave");
    if (waveCanvas) {
        const slot = createFxSlot(waveCanvas, WAVE_FX, {
            key: "wave",
            forced: params.get("wave"),
            onChange: (effect) => {
                waveCanvas.title = `${effect.label} · click to switch`;
                waveCanvas.setAttribute("aria-label", `Signal feed: ${effect.label}. Activate to switch.`);
            }
        });
        slots.push(slot);
        bindCycle(waveCanvas, slot);
    }

    // On phones an open window covers the whole stage, so drawing behind it only burns battery.
    const compact = window.matchMedia(COMPACT_QUERY);
    const frame = (now) => {
        rafId = window.requestAnimationFrame(frame);
        if (now - lastFrame < 40 || (compact.matches && document.body.classList.contains("has-windows"))) {
            return;
        }
        lastFrame = now;
        const time = now / 1000 + 100;
        slots.forEach((slot) => slot.draw(time));
    };

    const start = () => {
        if (!rafId && prefs.get("motion") && !document.hidden) {
            rafId = window.requestAnimationFrame(frame);
        }
    };

    const stop = () => {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
    };

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            stop();
        } else {
            start();
        }
    });

    return { start, stop };
}

const BANNER_PHRASES = [
    { text: "A QUIET PLACE FOR NOTES", glyph: ["N", "B"] },
    { text: "HIGH PERFORMANCE COMPUTING", glyph: ["H", "PC"] },
    { text: "GPU SYSTEMS AND KERNELS", glyph: ["G", "PU"] },
    { text: "COMPUTER VISION", glyph: ["C", "V"] },
    { text: "QUANTUM CHEMISTRY", glyph: ["Q", "C"] }
];

function setupBanner() {
    const target = document.getElementById("banner-text");
    const glyphA = document.getElementById("glyph-a");
    const glyphB = document.getElementById("glyph-b");
    if (!target) {
        return { start() {}, stop() {} };
    }

    let phraseIndex = 0;
    let charIndex = BANNER_PHRASES[0].text.length;
    let deleting = true;
    let timer = 0;

    const setGlyph = (phrase) => {
        if (glyphA && glyphB) {
            glyphA.textContent = phrase.glyph[0];
            glyphB.textContent = phrase.glyph[1];
        }
    };

    const tick = () => {
        const phrase = BANNER_PHRASES[phraseIndex];
        if (!deleting) {
            charIndex += 1;
            target.textContent = phrase.text.slice(0, charIndex);
            if (charIndex >= phrase.text.length) {
                deleting = true;
                timer = window.setTimeout(tick, 2800);
                return;
            }
            timer = window.setTimeout(tick, 70 + Math.random() * 50);
            return;
        }

        charIndex -= 1;
        target.textContent = phrase.text.slice(0, Math.max(charIndex, 0));
        if (charIndex <= 0) {
            deleting = false;
            phraseIndex = (phraseIndex + 1) % BANNER_PHRASES.length;
            setGlyph(BANNER_PHRASES[phraseIndex]);
            timer = window.setTimeout(tick, 420);
            return;
        }
        timer = window.setTimeout(tick, 28);
    };

    return {
        start() {
            window.clearTimeout(timer);
            timer = window.setTimeout(tick, 2400);
        },
        stop() {
            window.clearTimeout(timer);
            const phrase = BANNER_PHRASES[phraseIndex];
            target.textContent = phrase.text;
            charIndex = phrase.text.length;
            deleting = true;
            setGlyph(phrase);
        }
    };
}

/* =====================================================================
   Window manager
   ===================================================================== */

const WINDOW_GROUPS = [
    { key: "profile", label: "PROFILE" },
    { key: "blog", label: "BLOG" },
    { key: "photos", label: "PHOTOS" }
];

const SIZE_PRESETS = {
    small: { w: 600, h: 520 },
    tall: { w: 640, h: 720 },
    medium: { w: 860, h: 640 },
    large: { w: 1060, h: 2000 }
};

const WINDOW_ICONS = {
    minimize: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 11.5h10"/></svg>',
    maximize: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3h10v10H3z"/><path d="M3 5.5h10"/></svg>',
    restore: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 3H13v7.5"/><path d="M3 5.5h7.5V13H3z"/></svg>',
    close: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>'
};

function createWindowManager() {
    const layer = document.getElementById("window-layer");
    const compactQuery = window.matchMedia(COMPACT_QUERY);
    const windows = new Map();
    const changeListeners = new Set();
    const scrollListeners = new Set();
    const layoutListeners = new Set();
    let zCounter = 30;
    let serial = 0;
    let focusedId = null;

    const isCompact = () => compactQuery.matches;
    const notify = () => changeListeners.forEach((listener) => listener());
    const notifyScroll = () => scrollListeners.forEach((listener) => listener());
    const notifyLayout = () => layoutListeners.forEach((listener) => listener());
    // Window size changes (CSS resize handle, maximize) feed the minimap.
    const sizeObserver = "ResizeObserver" in window ? new ResizeObserver(notifyLayout) : null;

    function clampGeometry(geometry) {
        const lw = layer.clientWidth;
        const lh = layer.clientHeight;
        const width = Math.max(Math.min(geometry.width, lw - 8), Math.min(320, lw));
        const height = Math.max(Math.min(geometry.height, lh - 8), Math.min(220, lh));
        const left = Math.min(Math.max(geometry.left, 4), Math.max(4, lw - width - 4));
        const top = Math.min(Math.max(geometry.top, 4), Math.max(4, lh - height - 4));
        return { left, top, width, height };
    }

    function applyGeometry(element, geometry) {
        element.style.left = `${Math.round(geometry.left)}px`;
        element.style.top = `${Math.round(geometry.top)}px`;
        element.style.width = `${Math.round(geometry.width)}px`;
        element.style.height = `${Math.round(geometry.height)}px`;
    }

    function readGeometry(element) {
        return {
            left: element.offsetLeft,
            top: element.offsetTop,
            width: element.offsetWidth,
            height: element.offsetHeight
        };
    }

    function place(win, geometry) {
        if (geometry) {
            applyGeometry(win.el, clampGeometry(geometry));
            return;
        }

        const lw = layer.clientWidth;
        const lh = layer.clientHeight;
        const margin = 14;
        const cascade = (windows.size % 6) * 26;
        const preset = SIZE_PRESETS[win.size] || SIZE_PRESETS.medium;
        const width = Math.min(preset.w, lw - margin * 2);
        const height = Math.min(preset.h, lh - margin * 2 - cascade);
        const left = Math.max(margin, (lw - width) / 2 - 70 + cascade);
        const top = Math.max(margin, (lh - height) / 2 - 30 + cascade);
        applyGeometry(win.el, clampGeometry({ left, top, width, height }));
    }

    function build(win) {
        const element = document.createElement("section");
        element.className = "hud-window";
        element.setAttribute("role", "dialog");
        element.setAttribute("aria-label", win.title);
        element.dataset.windowId = win.id;
        element.dataset.group = win.group;
        element.innerHTML = `
            <span class="win-fx" aria-hidden="true"></span>
            <span class="win-fx-hud" aria-hidden="true"><i class="fx-tick-l"></i><i class="fx-tick-t"></i><i class="fx-tick-b"></i></span>
            <span class="win-sweep" aria-hidden="true"></span>
            <header class="win-bar">
                <span class="win-signal" aria-hidden="true"></span>
                <p class="win-kind">${escapeHtml(win.kind)} <em>${escapeHtml(win.code || "")}</em></p>
                <p class="win-title" title="${escapeHtml(win.title)}">${escapeHtml(win.title)}</p>
                <span class="win-ticks" aria-hidden="true"></span>
                ${win.tag ? `<span class="chip chip-coral win-tag">${escapeHtml(win.tag)}</span>` : ""}
                <div class="win-controls">
                    <button type="button" data-win-action="minimize" aria-label="Minimize" title="Minimize">${WINDOW_ICONS.minimize}</button>
                    <button type="button" data-win-action="fullscreen" aria-label="Fullscreen" aria-pressed="false" title="Fullscreen">${WINDOW_ICONS.maximize}</button>
                    <button type="button" data-win-action="close" aria-label="Close" title="Close">${WINDOW_ICONS.close}</button>
                </div>
            </header>
            <div class="win-rule" aria-hidden="true"></div>
            <div class="win-body"></div>
            <footer class="win-status">
                <span class="win-progress" aria-hidden="true"></span>
                <span>WIN-${pad(win.serial)} · ${escapeHtml(win.group.toUpperCase())}</span>
                <span class="win-status-mid">${escapeHtml(win.status || "")}</span>
                <span data-win-scroll>SCROLL 000%</span>
            </footer>
        `;
        return element;
    }

    function syncFocusClasses() {
        windows.forEach((win) => win.el.classList.toggle("is-focused", win.id === focusedId));
    }

    function focusTopmost() {
        let best = null;
        windows.forEach((win) => {
            if (win.minimized) {
                return;
            }
            if (!best || Number(win.el.style.zIndex) > Number(best.el.style.zIndex)) {
                best = win;
            }
        });
        focusedId = best ? best.id : null;
        syncFocusClasses();
    }

    function focus(id) {
        const win = windows.get(id);
        if (!win) {
            return;
        }

        if (win.minimized) {
            setMinimized(win, false);
        }
        zCounter += 1;
        win.el.style.zIndex = String(zCounter);
        focusedId = id;
        syncFocusClasses();
        notify();
    }

    function setMinimized(win, minimized) {
        win.minimized = minimized;
        win.el.classList.toggle("is-minimized", minimized);
        win.el.inert = minimized;
        if (minimized) {
            win.el.setAttribute("aria-hidden", "true");
        } else {
            win.el.removeAttribute("aria-hidden");
        }
    }

    function minimize(id) {
        const win = windows.get(id);
        if (!win || win.minimized) {
            return;
        }

        setMinimized(win, true);
        if (focusedId === id) {
            focusTopmost();
        }
        notify();
    }

    function setFullscreen(win, fullscreen) {
        win.fullscreen = fullscreen;
        win.el.classList.toggle("is-fullscreen", fullscreen);
        const button = win.el.querySelector('[data-win-action="fullscreen"]');
        if (button) {
            button.innerHTML = fullscreen ? WINDOW_ICONS.restore : WINDOW_ICONS.maximize;
            button.setAttribute("aria-pressed", String(fullscreen));
            button.title = fullscreen ? "Restore" : "Fullscreen";
        }
    }

    function toggleFullscreen(id) {
        const win = windows.get(id);
        if (!win || isCompact()) {
            return;
        }

        win.autoFullscreen = false;
        setFullscreen(win, !win.fullscreen);
        focus(id);
    }

    function close(id, { instant = false } = {}) {
        const win = windows.get(id);
        if (!win) {
            return;
        }

        windows.delete(id);
        if (sizeObserver) {
            sizeObserver.unobserve(win.el);
        }
        if (focusedId === id) {
            focusTopmost();
        }

        if (instant || prefersReducedMotion) {
            win.el.remove();
        } else {
            win.el.classList.add("is-closing");
            window.setTimeout(() => win.el.remove(), 170);
        }
        notify();
    }

    function updateScrollReadout(win) {
        const percent = Math.round(scrollProgress(win.body) * 100);
        const readout = win.el.querySelector("[data-win-scroll]");
        if (readout) {
            readout.textContent = `SCROLL ${pad(percent)}%`;
        }
        win.el.style.setProperty("--scroll", `${percent}%`);
    }

    function startDrag(event, win) {
        if (event.button !== 0 || event.target.closest("button, a, input") || win.fullscreen || isCompact()) {
            return;
        }

        const bar = event.currentTarget;
        const { el } = win;
        const startX = event.clientX;
        const startY = event.clientY;
        const startLeft = el.offsetLeft;
        const startTop = el.offsetTop;
        const width = el.offsetWidth;
        const height = el.offsetHeight;

        bar.setPointerCapture(event.pointerId);
        el.classList.add("is-dragging");

        const onMove = (moveEvent) => {
            const geometry = clampGeometry({
                left: startLeft + moveEvent.clientX - startX,
                top: startTop + moveEvent.clientY - startY,
                width,
                height
            });
            el.style.left = `${Math.round(geometry.left)}px`;
            el.style.top = `${Math.round(geometry.top)}px`;
            notifyLayout();
        };

        const onEnd = () => {
            el.classList.remove("is-dragging");
            bar.removeEventListener("pointermove", onMove);
            bar.removeEventListener("pointerup", onEnd);
            bar.removeEventListener("pointercancel", onEnd);
        };

        bar.addEventListener("pointermove", onMove);
        bar.addEventListener("pointerup", onEnd);
        bar.addEventListener("pointercancel", onEnd);
        event.preventDefault();
    }

    function bind(win) {
        const { el } = win;
        el.addEventListener("pointerdown", () => {
            if (focusedId !== win.id) {
                focus(win.id);
            }
        });

        el.querySelector(".win-controls").addEventListener("click", (event) => {
            const button = event.target.closest("[data-win-action]");
            if (!button) {
                return;
            }

            const action = button.dataset.winAction;
            if (action === "minimize") {
                minimize(win.id);
            } else if (action === "fullscreen") {
                toggleFullscreen(win.id);
            } else if (action === "close") {
                close(win.id);
            }
        });

        const bar = el.querySelector(".win-bar");
        bar.addEventListener("pointerdown", (event) => startDrag(event, win));
        bar.addEventListener("dblclick", (event) => {
            if (!event.target.closest("button")) {
                toggleFullscreen(win.id);
            }
        });

        win.body.addEventListener("scroll", () => {
            updateScrollReadout(win);
            if (focusedId === win.id) {
                notifyScroll();
            }
        }, { passive: true });
    }

    function open(spec) {
        if (windows.has(spec.id)) {
            focus(spec.id);
            return windows.get(spec.id);
        }

        serial += 1;
        const win = {
            ...spec,
            serial,
            minimized: false,
            fullscreen: false,
            autoFullscreen: false
        };
        win.el = build(win);
        win.body = win.el.querySelector(".win-body");
        layer.appendChild(win.el);
        place(win, spec.geometry);
        windows.set(win.id, win);

        try {
            spec.render(win.body, win);
        } catch (error) {
            console.error(error);
            win.body.innerHTML = '<p class="empty-state">RENDER FAILURE.</p>';
        }

        bind(win);

        if (isCompact()) {
            win.autoFullscreen = true;
            setFullscreen(win, true);
        } else if (spec.geometry && spec.geometry.fullscreen) {
            setFullscreen(win, true);
        }

        if (sizeObserver) {
            sizeObserver.observe(win.el);
        }
        focus(win.id);
        scrambleText(win.el.querySelector(".win-title"), win.title, 520);
        return win;
    }

    function activate(id) {
        const win = windows.get(id);
        if (!win) {
            return;
        }

        if (win.minimized || focusedId !== id) {
            focus(id);
        } else {
            minimize(id);
        }
    }

    function showDesktop() {
        const list = Array.from(windows.values());
        if (!list.length) {
            return;
        }

        const anyVisible = list.some((win) => !win.minimized);
        list.forEach((win) => setMinimized(win, anyVisible));
        if (anyVisible) {
            focusedId = null;
            syncFocusClasses();
            notify();
        } else {
            focusTopmost();
            if (focusedId) {
                focus(focusedId);
            } else {
                notify();
            }
        }
    }

    function geometryOf(id) {
        const win = windows.get(id);
        if (!win) {
            return null;
        }
        return { ...readGeometry(win.el), fullscreen: win.fullscreen && !win.autoFullscreen };
    }

    function handleEscape() {
        const win = focusedId ? windows.get(focusedId) : null;
        if (!win || !win.fullscreen || isCompact()) {
            return false;
        }
        toggleFullscreen(win.id);
        return true;
    }

    if ("ResizeObserver" in window) {
        new ResizeObserver(() => {
            windows.forEach((win) => {
                // A maximized window's inline geometry is its restore size; leave it alone.
                if (!win.fullscreen) {
                    applyGeometry(win.el, clampGeometry(readGeometry(win.el)));
                }
            });
            notifyLayout();
        }).observe(layer);
    }

    compactQuery.addEventListener("change", () => {
        windows.forEach((win) => {
            if (isCompact() && !win.fullscreen) {
                win.autoFullscreen = true;
                setFullscreen(win, true);
            } else if (!isCompact() && win.autoFullscreen) {
                win.autoFullscreen = false;
                setFullscreen(win, false);
            }
        });
    });

    return {
        open,
        close,
        focus,
        minimize,
        activate,
        showDesktop,
        geometryOf,
        handleEscape,
        has: (id) => windows.has(id),
        get: (id) => windows.get(id) || null,
        list: () => Array.from(windows.values()),
        focused: () => (focusedId ? windows.get(focusedId) || null : null),
        onChange: (listener) => changeListeners.add(listener),
        onScroll: (listener) => scrollListeners.add(listener),
        onLayout: (listener) => layoutListeners.add(listener),
        layer
    };
}

/* =====================================================================
   Window content renderers
   ===================================================================== */

function renderSourceInto(name) {
    return (body) => {
        const source = document.querySelector(`.window-sources [data-source="${name}"]`);
        body.innerHTML = source ? source.innerHTML : '<p class="empty-state">NO DATA.</p>';
        body.querySelectorAll("[data-year]").forEach((element) => {
            element.textContent = String(new Date().getFullYear());
        });
    };
}

function getBlogCategories() {
    const preferred = ["CUDA 高性能计算", "HPC", "AI Systems", "CUDA", "AI", "CUDA 编程基础"];
    const existing = new Set(manifest.blogs.map((item) => item.category || "UNSORTED"));
    const ordered = preferred.filter((category) => existing.has(category));
    const others = Array.from(existing).filter((category) => !preferred.includes(category));
    return [ALL_CATEGORY, ...ordered, ...others];
}

function filterBlogs(state) {
    const query = state.query.trim().toLowerCase();
    return manifest.blogs.filter((item) => {
        if (state.category !== ALL_CATEGORY && (item.category || "UNSORTED") !== state.category) {
            return false;
        }

        if (!query) {
            return true;
        }

        return [item.title, item.summary, item.category, ...(item.tags || [])]
            .filter(Boolean)
            .join(" ")
            .toLowerCase()
            .includes(query);
    });
}

function createBlogRow(item) {
    const number = manifest.blogs.length - manifest.blogs.indexOf(item);
    const tags = (item.tags || []).slice(0, 4).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
    return `
        <button class="idx-row" type="button" data-article="${escapeHtml(item.slug)}">
            <span class="idx-num">#${pad(number)}</span>
            <span class="idx-main">
                <span class="idx-title">${escapeHtml(item.title)}</span>
                <span class="idx-summary">${escapeHtml(item.summary || "")}</span>
                ${tags ? `<span class="idx-tags">${tags}</span>` : ""}
            </span>
            <span class="idx-side">
                <span class="idx-date">${formatDate(item.date)}</span>
                <span class="idx-cat">${escapeHtml(item.category || "UNSORTED")}</span>
            </span>
        </button>
    `;
}

function renderBlogIndex(body) {
    const state = { query: "", category: ALL_CATEGORY };
    const categories = getBlogCategories();

    body.innerHTML = `
        <div class="idx">
            <div class="idx-tools">
                <label class="hud-search">
                    <span class="hud-search-label">QUERY</span>
                    <input type="search" placeholder="SEARCH TITLE / TAG / SUMMARY" autocomplete="off" data-blog-search>
                </label>
                <div class="idx-filter" role="toolbar" aria-label="Categories" data-blog-filter></div>
            </div>
            <p class="idx-count" data-blog-count></p>
            <div class="idx-list" data-blog-list></div>
        </div>
    `;

    const search = body.querySelector("[data-blog-search]");
    const filter = body.querySelector("[data-blog-filter]");
    const count = body.querySelector("[data-blog-count]");
    const list = body.querySelector("[data-blog-list]");

    const renderFilter = () => {
        filter.innerHTML = categories
            .map((category) => {
                const active = category === state.category;
                return `<button class="filter-chip${active ? " is-active" : ""}" type="button" data-category="${escapeHtml(category)}" aria-pressed="${active}">${escapeHtml(category)}</button>`;
            })
            .join("");
    };

    const renderList = () => {
        const items = filterBlogs(state);
        count.textContent = `SHOWING ${pad(items.length)} / ${pad(manifest.blogs.length)}`;
        list.innerHTML = items.length
            ? items.map(createBlogRow).join("")
            : '<p class="empty-state">NO MATCHING SIGNAL.</p>';
    };

    search.addEventListener("input", () => {
        state.query = search.value;
        renderList();
    });

    filter.addEventListener("click", (event) => {
        const button = event.target.closest("[data-category]");
        if (!button) {
            return;
        }
        state.category = button.dataset.category;
        renderFilter();
        renderList();
    });

    renderFilter();
    renderList();
}

function renderArticleInto(body, article) {
    const showCover = !articleCoverDuplicatesBody(article);
    body.innerHTML = `
        <div class="doc">
            <header class="doc-head">
                <p class="doc-meta">
                    <span class="doc-date">${formatDate(article.date)}</span>
                    <span class="chip">${escapeHtml(article.category || "NOTE")}</span>
                    <a class="doc-link" href="blog.html?slug=${encodeURIComponent(article.slug)}" target="_blank" rel="noopener">PERMALINK ↗</a>
                </p>
                <h1 class="doc-title">${escapeHtml(article.title)}</h1>
                ${article.summary ? `<p class="doc-summary">${escapeHtml(article.summary)}</p>` : ""}
                ${renderTagRow(article.tags)}
            </header>
            ${showCover ? `<figure class="doc-cover"><img src="${escapeHtml(article.coverImage)}" alt="${escapeHtml(article.title)}"></figure>` : ""}
            <article class="markdown-body"></article>
            <footer class="doc-end"><span>END OF TRANSMISSION</span></footer>
        </div>
    `;
    fillArticleBody(body.querySelector(".markdown-body"), article);
}

function photoImages(item) {
    return item.images && item.images.length ? item.images : [item.image];
}

function createPhotoCard(item, index) {
    const shots = photoImages(item).length;
    return `
        <button class="photo-card" type="button" data-photo="${escapeHtml(item.slug)}">
            <span class="photo-thumb" data-frame="F-${pad(index + 1, 2)}">
                <img src="${escapeHtml(item.image)}" alt="${escapeHtml(item.title)}" loading="lazy">
                ${shots > 1 ? `<span class="photo-count">${pad(shots, 2)} PHOTOS</span>` : ""}
            </span>
            <span class="photo-meta">${formatDate(item.date)}</span>
            <span class="photo-title">${escapeHtml(item.title)}</span>
        </button>
    `;
}

function renderPhotoIndex(body) {
    body.innerHTML = manifest.album.length
        ? `
            <p class="idx-count" style="margin-top:0">FRAMES ${pad(manifest.album.length)} · SELECT TO DECODE</p>
            <div class="photo-grid">${manifest.album.map(createPhotoCard).join("")}</div>
        `
        : '<p class="empty-state">PHOTO ESSAYS ARE STILL BEING SORTED.</p>';
}

function renderPhotoFigure(item) {
    const images = photoImages(item);
    const image = `<img class="zoomable" src="${escapeHtml(images[0])}" alt="${escapeHtml(item.title)}">`;
    if (images.length < 2) {
        return `<figure class="photo-figure">${image}</figure>`;
    }

    return `
        <figure class="photo-figure is-set" data-shot="0">
            <div class="photo-stage">
                ${image}
                <button class="photo-arrow is-prev" type="button" data-shot-step="-1" aria-label="上一张照片"></button>
                <button class="photo-arrow is-next" type="button" data-shot-step="1" aria-label="下一张照片"></button>
            </div>
            <figcaption class="photo-strip">
                <span class="photo-ticks" aria-hidden="true">${images.map((_, i) => `<i${i ? "" : ' class="is-on"'}></i>`).join("")}</span>
                <span class="photo-shot-count" aria-live="polite">01 / ${pad(images.length, 2)}</span>
            </figcaption>
        </figure>
    `;
}

function preloadShots(images, index) {
    [index + 1, index - 1].forEach((i) => {
        new Image().src = images[(i + images.length) % images.length];
    });
}

// Cycles through the photos of one set without leaving its window.
function stepShot(button) {
    const figure = button.closest(".photo-figure");
    const slug = button.closest(".hud-window").dataset.windowId.replace(/^photo:/, "");
    const item = manifest.album.find((entry) => entry.slug === slug);
    if (!item) {
        return;
    }

    const images = photoImages(item);
    const next = (Number(figure.dataset.shot) + Number(button.dataset.shotStep) + images.length) % images.length;
    const image = figure.querySelector("img");
    const settle = () => figure.classList.remove("is-loading");

    figure.dataset.shot = next;
    figure.classList.add("is-loading");
    image.onload = settle;
    image.onerror = settle;
    image.src = images[next];
    image.alt = `${item.title} (${next + 1}/${images.length})`;
    figure.querySelector(".photo-shot-count").textContent = `${pad(next + 1, 2)} / ${pad(images.length, 2)}`;
    figure.querySelectorAll(".photo-ticks i").forEach((tick, i) => tick.classList.toggle("is-on", i === next));
    preloadShots(images, next);
}

function renderPhotoInto(body, item, index) {
    const total = manifest.album.length;
    body.innerHTML = `
        <div class="photo-view">
            ${renderPhotoFigure(item)}
            <div class="photo-text">
                <p class="doc-meta">
                    <span class="doc-date">${formatDate(item.date)}</span>
                    <span class="chip">FRAME ${pad(index + 1, 2)} / ${pad(total, 2)}</span>
                </p>
                <h2 class="doc-title">${escapeHtml(item.title)}</h2>
                ${renderTagRow(item.tags)}
                <article class="markdown-body" style="margin-top:18px">${renderMarkdown(stripLeadingTitle(item.markdown, item.title))}</article>
                ${total > 1 ? `
                    <div class="photo-nav">
                        <button class="hud-button" type="button" data-photo-step="-1">◂ PREV</button>
                        <button class="hud-button" type="button" data-photo-step="1">NEXT ▸</button>
                    </div>
                ` : ""}
            </div>
        </div>
    `;
    typesetMath(body);

    const images = photoImages(item);
    if (images.length > 1) {
        preloadShots(images, 0);
    }
}

const CORE_WINDOWS = {
    intro: { group: "profile", kind: "INTRO", code: "Ix", title: "Profile // AzathothLXL", tag: "ID", size: "medium", status: "IDENT VERIFIED", render: renderSourceInto("intro") },
    resume: { group: "profile", kind: "RESUME", code: "Cv", title: "Resume // Research Record", tag: "CV", size: "large", status: "04 SECTIONS", render: renderSourceInto("resume") },
    contact: { group: "profile", kind: "CONTACT", code: "Cx", title: "Contact // Comm Link", tag: "LINK", size: "tall", status: "03 CHANNELS · 01 NODE", render: renderSourceInto("contact") },
    blog: { group: "blog", kind: "BLOG", code: "Rx", title: "Article Index", tag: "INDEX", size: "large", status: `${pad(manifest.blogs.length)} ENTRIES`, render: renderBlogIndex },
    photos: { group: "photos", kind: "PHOTOS", code: "Px", title: "Photo Essay Index", tag: "INDEX", size: "large", status: `${pad(manifest.album.length)} FRAMES`, render: renderPhotoIndex }
};

function openCore(wm, key) {
    const spec = CORE_WINDOWS[key];
    if (spec) {
        wm.open({ id: key, ...spec });
    }
}

function openArticle(wm, slug) {
    const article = manifest.blogs.find((item) => item.slug === slug);
    if (!article) {
        return;
    }

    wm.open({
        id: `article:${slug}`,
        group: "blog",
        kind: "ARTICLE",
        code: "Rx",
        title: article.title,
        tag: article.category || "NOTE",
        size: "large",
        status: `${formatDate(article.date)} · ${articleReadingStats(article)}`,
        render: (body) => renderArticleInto(body, article)
    });
}

function openPhoto(wm, slug, geometry) {
    const index = manifest.album.findIndex((item) => item.slug === slug);
    if (index < 0) {
        return;
    }

    const item = manifest.album[index];
    wm.open({
        id: `photo:${slug}`,
        group: "photos",
        kind: "PHOTO",
        code: "Px",
        title: item.title,
        tag: `F-${pad(index + 1, 2)}`,
        size: "large",
        status: `${formatDate(item.date)} · FRAME ${pad(index + 1, 2)}/${pad(manifest.album.length, 2)}`,
        geometry,
        render: (body) => renderPhotoInto(body, item, index)
    });
}

function stepPhoto(wm, button) {
    const windowElement = button.closest(".hud-window");
    if (!windowElement) {
        return;
    }

    const id = windowElement.dataset.windowId;
    const slug = id.replace(/^photo:/, "");
    const index = manifest.album.findIndex((item) => item.slug === slug);
    if (index < 0) {
        return;
    }

    const total = manifest.album.length;
    const next = manifest.album[(index + Number(button.dataset.photoStep) + total) % total];
    const nextId = `photo:${next.slug}`;
    if (wm.has(nextId)) {
        wm.focus(nextId);
        return;
    }

    // Swap the content in place: same position, size and fullscreen state.
    const geometry = wm.geometryOf(id);
    wm.close(id, { instant: true });
    openPhoto(wm, next.slug, geometry);
}

/* =====================================================================
   HUD chrome: taskbar, nav state, stats, clocks, gauge, prefs
   ===================================================================== */

function setupTaskbar(wm) {
    const taskbar = document.getElementById("taskbar");
    const count = document.getElementById("window-count");
    const bottomCount = document.getElementById("bottom-window-count");
    const toggle = document.getElementById("taskbar-toggle");
    const toggleCount = document.getElementById("taskbar-toggle-count");
    const scrim = document.getElementById("taskbar-scrim");
    if (!taskbar) {
        return;
    }

    const setDrawer = (open) => {
        document.body.classList.toggle("taskbar-open", open);
        if (toggle) {
            toggle.setAttribute("aria-expanded", String(open));
        }
    };

    let knownIds = new Set();

    const render = () => {
        const list = wm.list();
        const focused = wm.focused();
        const previousIds = knownIds;
        knownIds = new Set(list.map((win) => win.id));
        if (count) count.textContent = String(list.length);
        if (bottomCount) bottomCount.textContent = pad(list.length, 2);
        if (toggleCount) toggleCount.textContent = String(list.length);
        document.body.classList.toggle("has-windows", list.some((win) => !win.minimized));
        document.body.classList.toggle("has-window-list", list.length > 0);

        if (!list.length) {
            taskbar.innerHTML = '<p class="taskbar-empty">NO ACTIVE WINDOWS<span>SELECT A CHANNEL ON THE LEFT</span></p>';
            return;
        }

        taskbar.innerHTML = WINDOW_GROUPS.map((group) => {
            const items = list.filter((win) => win.group === group.key);
            if (!items.length) {
                return "";
            }

            const rows = items.map((win) => {
                const state = [
                    win.minimized ? "is-minimized" : "",
                    focused && focused.id === win.id ? "is-focused" : "",
                    previousIds.has(win.id) ? "" : "is-new"
                ].filter(Boolean).join(" ");
                return `
                    <li class="tb-item ${state}">
                        <button class="tb-open" type="button" data-window-target="${escapeHtml(win.id)}" title="${escapeHtml(win.title)}">
                            <span class="tb-dot" aria-hidden="true"></span>
                            <span class="tb-title">${escapeHtml(win.title)}</span>
                        </button>
                        <button class="tb-close" type="button" data-window-close="${escapeHtml(win.id)}" aria-label="Close ${escapeHtml(win.title)}">×</button>
                    </li>
                `;
            }).join("");

            return `
                <div class="tb-group">
                    <p class="tb-group-head"><span>${group.label}</span><em>${pad(items.length, 2)}</em></p>
                    <ul class="tb-list">${rows}</ul>
                </div>
            `;
        }).join("");
    };

    taskbar.addEventListener("click", (event) => {
        const closeButton = event.target.closest("[data-window-close]");
        if (closeButton) {
            wm.close(closeButton.dataset.windowClose);
            return;
        }

        const target = event.target.closest("[data-window-target]");
        if (target) {
            wm.activate(target.dataset.windowTarget);
            setDrawer(false);
        }
    });

    if (toggle) {
        toggle.addEventListener("click", () => setDrawer(!document.body.classList.contains("taskbar-open")));
    }

    if (scrim) {
        scrim.addEventListener("click", () => setDrawer(false));
    }

    escapeHandlers.push(() => {
        if (!document.body.classList.contains("taskbar-open")) {
            return false;
        }
        setDrawer(false);
        return true;
    });

    wm.onChange(render);
    render();

    return { closeDrawer: () => setDrawer(false) };
}

function setupNavState(wm) {
    const buttons = document.querySelectorAll("[data-nav-key]");
    const groupKeys = { blog: "blog", photos: "photos" };
    const update = () => {
        const list = wm.list();
        buttons.forEach((button) => {
            const key = button.dataset.navKey;
            const open = wm.has(key) || (groupKeys[key] && list.some((win) => win.group === groupKeys[key]));
            button.classList.toggle("is-open", Boolean(open));
        });
    };
    wm.onChange(update);
    update();

    buttons.forEach((button) => {
        const label = button.querySelector(".nav-label");
        if (!label) {
            return;
        }
        const text = label.textContent;
        const decode = () => scrambleText(label, text, 340);
        button.addEventListener("pointerenter", decode);
        button.addEventListener("focus", decode);
    });
}

function setupMinimap(wm) {
    const map = document.getElementById("minimap");
    const layer = wm.layer;
    if (!map || !layer) {
        return;
    }

    let frame = 0;
    const render = () => {
        frame = 0;
        const lw = Math.max(layer.clientWidth, 1);
        const lh = Math.max(layer.clientHeight, 1);
        map.style.aspectRatio = `${lw} / ${lh}`;

        const list = wm.list().sort((a, b) => Number(a.el.style.zIndex) - Number(b.el.style.zIndex));
        if (!list.length) {
            map.innerHTML = '<p class="minimap-empty">NO SIGNAL</p>';
            return;
        }

        const focused = wm.focused();
        const percent = (value, total) => `${Math.max(0, Math.min(100, (value / total) * 100)).toFixed(2)}%`;
        map.innerHTML = list.map((win) => {
            const { el } = win;
            const state = [
                win.minimized ? "is-minimized" : "",
                focused && focused.id === win.id ? "is-focused" : ""
            ].filter(Boolean).join(" ");
            const style = [
                `left:${percent(el.offsetLeft, lw)}`,
                `top:${percent(el.offsetTop, lh)}`,
                `width:${percent(el.offsetWidth, lw)}`,
                `height:${percent(el.offsetHeight, lh)}`
            ].join(";");
            return `<button class="mm-win ${state}" type="button" style="${style}" data-window-target="${escapeHtml(win.id)}" title="${escapeHtml(win.title)}" aria-label="Focus ${escapeHtml(win.title)}">${pad(win.serial)}</button>`;
        }).join("");
    };

    const schedule = () => {
        if (!frame) {
            frame = window.requestAnimationFrame(render);
        }
    };

    map.addEventListener("click", (event) => {
        const target = event.target.closest("[data-window-target]");
        if (target) {
            wm.focus(target.dataset.windowTarget);
        }
    });

    wm.onChange(schedule);
    wm.onLayout(schedule);
    schedule();
}

function setupStageCursor() {
    const stage = document.getElementById("hud-stage");
    const grid = stage ? stage.querySelector(".stage-grid") : null;
    const readout = document.getElementById("cursor-readout");
    if (!stage || !grid) {
        return;
    }

    const rows = "ABCDEFG";
    let frame = 0;
    let lastEvent = null;

    const clear = () => {
        grid.classList.remove("is-tracking");
        if (readout) {
            readout.textContent = "--·--";
        }
    };

    const update = () => {
        frame = 0;
        const rect = grid.getBoundingClientRect();
        const x = lastEvent.clientX - rect.left;
        const y = lastEvent.clientY - rect.top;
        if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
            clear();
            return;
        }

        grid.classList.add("is-tracking");
        grid.style.setProperty("--mx", `${x.toFixed(1)}px`);
        grid.style.setProperty("--my", `${y.toFixed(1)}px`);
        if (readout) {
            const column = Math.min(12, Math.floor(x / (rect.width / 12)) + 1);
            const row = rows[Math.min(6, Math.floor(y / (rect.height / 7)))];
            readout.textContent = `${row}-${pad(column, 2)} · ${pad(Math.round(x), 4)},${pad(Math.round(y), 4)}`;
        }
    };

    stage.addEventListener("pointermove", (event) => {
        if (event.pointerType === "touch") {
            return;
        }
        lastEvent = event;
        if (!frame) {
            frame = window.requestAnimationFrame(update);
        }
    }, { passive: true });
    stage.addEventListener("pointerleave", clear);
}

function setupStats() {
    const values = {
        articles: pad(manifest.blogs.length),
        photos: pad(manifest.album.length),
        entries: pad(manifest.blogs.length + manifest.album.length, 4),
        sync: formatDate(manifest.generatedAt || (manifest.blogs[0] && manifest.blogs[0].date) || "")
    };

    document.querySelectorAll("[data-stat]").forEach((element) => {
        const value = values[element.dataset.stat];
        if (value !== undefined) {
            element.textContent = value;
        }
    });

    const latest = document.getElementById("dp-latest");
    if (latest) {
        latest.innerHTML = manifest.blogs.slice(0, 3).map((item, index) => `
            <button class="dp-latest-row" type="button" data-article="${escapeHtml(item.slug)}" title="${escapeHtml(item.title)}">
                <span class="dp-ext">EXT${index + 1}</span>
                <span class="dp-latest-date">${formatDate(item.date)}</span>
                <span class="dp-latest-title">${escapeHtml(item.title)}</span>
            </button>
        `).join("");
    }

    const codes = document.getElementById("topbar-codes");
    if (codes) {
        const categories = new Set(manifest.blogs.map((item) => item.category)).size;
        const tags = new Set(manifest.blogs.flatMap((item) => item.tags || [])).size;
        const dates = manifest.blogs.map((item) => item.date).filter(Boolean).sort();
        codes.textContent = [
            `CAT ${pad(categories, 2)}   TAG ${pad(tags)}   RSS ON`,
            `NEW ${formatDate(dates[dates.length - 1] || "")}   OLD ${formatDate(dates[0] || "")}`,
            "SRC KNIGHT46.GITHUB.IO   MODE CONSOLE"
        ].join("\n");
    }
}

function setupClocks() {
    const uptime = document.getElementById("uptime");
    const clock = document.getElementById("local-clock");
    const dateLabel = document.getElementById("local-date");
    const session = document.getElementById("session-code");
    const viewport = document.getElementById("viewport-size");
    const started = Date.now();
    const two = (value) => pad(value, 2);

    if (session) {
        session.textContent = `S-${pad(Math.floor(Math.random() * 10000), 4)}`;
    }

    const tick = () => {
        const elapsed = Math.floor((Date.now() - started) / 1000);
        if (uptime) {
            uptime.textContent = `${two(Math.floor(elapsed / 3600) % 100)}:${two(Math.floor(elapsed / 60) % 60)}:${two(elapsed % 60)}`;
        }

        const now = new Date();
        if (clock) {
            clock.textContent = `${two(now.getHours())}:${two(now.getMinutes())}:${two(now.getSeconds())}`;
        }

        if (dateLabel) {
            const offset = -now.getTimezoneOffset();
            const sign = offset >= 0 ? "+" : "-";
            const hours = Math.floor(Math.abs(offset) / 60);
            const minutes = Math.abs(offset) % 60;
            dateLabel.textContent = `${now.getFullYear()}.${two(now.getMonth() + 1)}.${two(now.getDate())} · UTC${sign}${hours}${minutes ? `:${two(minutes)}` : ""}`;
        }
    };

    const updateViewport = () => {
        if (viewport) {
            viewport.textContent = `${window.innerWidth}×${window.innerHeight}`;
        }
    };

    tick();
    updateViewport();
    window.setInterval(tick, 1000);
    window.addEventListener("resize", updateViewport);
}

function setupGauge(wm) {
    const ticks = document.getElementById("gauge-ticks");
    const fill = document.getElementById("gauge-fill");
    const needle = document.getElementById("gauge-needle");
    const value = document.getElementById("gauge-value");
    const label = document.getElementById("gauge-label");

    if (ticks) {
        const lines = [];
        for (let i = 0; i <= 20; i += 1) {
            const angle = Math.PI - (i / 20) * Math.PI;
            const major = i % 5 === 0;
            const outer = 54;
            const inner = major ? 43 : 49;
            const x1 = (80 + Math.cos(angle) * outer).toFixed(2);
            const y1 = (82 - Math.sin(angle) * outer).toFixed(2);
            const x2 = (80 + Math.cos(angle) * inner).toFixed(2);
            const y2 = (82 - Math.sin(angle) * inner).toFixed(2);
            lines.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"${major ? ' class="is-major"' : ""}/>`);
        }
        ticks.innerHTML = lines.join("");
    }

    const update = () => {
        const win = wm.focused();
        const progress = win ? scrollProgress(win.body) : 0;
        if (fill) fill.style.strokeDasharray = `${(progress * 100).toFixed(1)} 100`;
        if (needle) needle.style.transform = `rotate(${-90 + progress * 180}deg)`;
        if (value) value.textContent = pad(Math.round(progress * 100));
        if (label) label.textContent = win ? win.title : "NO FOCUS";
    };

    wm.onChange(update);
    wm.onScroll(update);
    update();
}

function setupPrefs(visuals, banner) {
    const apply = () => {
        const motion = prefs.get("motion");
        const grid = prefs.get("grid");
        document.body.classList.toggle("motion-off", !motion);
        document.body.classList.toggle("grid-off", !grid);

        document.querySelectorAll("[data-pref]").forEach((button) => {
            const on = prefs.get(button.dataset.pref);
            button.setAttribute("aria-pressed", String(on));
            const stateLabel = button.querySelector("[data-pref-state]");
            if (stateLabel) {
                stateLabel.textContent = on ? "ON" : "OFF";
            }
        });

        if (motion) {
            visuals.start();
            banner.start();
        } else {
            visuals.stop();
            banner.stop();
        }
    };

    document.querySelectorAll("[data-pref]").forEach((button) => {
        button.addEventListener("click", () => {
            const key = button.dataset.pref;
            prefs.set(key, !prefs.get(key));
        });
    });

    prefs.onChange(apply);
    apply();
}

function openFromLocation(wm) {
    const params = new URLSearchParams(window.location.search);
    const aliases = {
        intro: "intro",
        blog: "blog",
        blogs: "blog",
        photos: "photos",
        album: "photos",
        resume: "resume",
        contact: "contact"
    };
    const hashKey = aliases[window.location.hash.replace(/^#/, "").toLowerCase()];
    if (hashKey) {
        openCore(wm, hashKey);
    }

    const article = params.get("article");
    if (article) {
        openArticle(wm, article);
    }

    const photo = params.get("photo");
    if (photo) {
        openPhoto(wm, photo);
    }
}

function initHud() {
    const wm = createWindowManager();
    const taskbar = setupTaskbar(wm);
    setupNavState(wm);
    setupMinimap(wm);
    setupStageCursor();
    setupStats();
    setupClocks();
    setupGauge(wm);
    setupPrefs(setupVisuals(), setupBanner());

    escapeHandlers.push(() => wm.handleEscape());

    // Hovering an article row for a moment (or focusing it) starts loading its body early.
    let prefetchTimer = 0;
    document.addEventListener("pointerover", (event) => {
        const trigger = event.target.closest("[data-article]");
        window.clearTimeout(prefetchTimer);
        if (trigger) {
            prefetchTimer = window.setTimeout(() => prefetchArticle(trigger.dataset.article), 140);
        }
    }, { passive: true });
    document.addEventListener("focusin", (event) => {
        const trigger = event.target.closest("[data-article]");
        if (trigger) {
            prefetchArticle(trigger.dataset.article);
        }
    });

    document.addEventListener("click", (event) => {
        const trigger = event.target.closest("[data-open], [data-article], [data-photo], [data-photo-step], [data-shot-step]");
        if (!trigger) {
            return;
        }

        if (trigger.hasAttribute("data-shot-step")) {
            stepShot(trigger);
            return;
        }

        if (trigger.hasAttribute("data-photo-step")) {
            stepPhoto(wm, trigger);
            return;
        }

        event.preventDefault();
        if (trigger.dataset.open) {
            openCore(wm, trigger.dataset.open);
        } else if (trigger.dataset.article) {
            openArticle(wm, trigger.dataset.article);
        } else if (trigger.dataset.photo) {
            openPhoto(wm, trigger.dataset.photo);
        }

        if (taskbar) {
            taskbar.closeDrawer();
        }
    });

    document.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
            return;
        }
        if (event.target.closest && event.target.closest("input, textarea, select, [contenteditable]")) {
            return;
        }

        const lightbox = document.getElementById("image-fullscreen");
        if (lightbox && !lightbox.hidden) {
            return;
        }

        const focused = wm.focused();
        if (!focused || !focused.id.startsWith("photo:")) {
            return;
        }

        const step = event.key === "ArrowLeft" ? "-1" : "1";
        // Arrow keys page through the set; a single-photo entry steps to the next entry instead.
        const button = focused.el.querySelector(`[data-shot-step="${step}"]`)
            || focused.el.querySelector(`[data-photo-step="${step}"]`);
        if (button) {
            button.click();
        }
    });

    const showDesktop = document.getElementById("show-desktop");
    if (showDesktop) {
        showDesktop.addEventListener("click", () => wm.showDesktop());
    }

    openFromLocation(wm);
    bootMark("hud");
}

/* =====================================================================
   Standalone article page (blog.html)
   ===================================================================== */

function renderTagPills(container, tags, category = "") {
    if (!container) {
        return;
    }

    const pills = [];
    if (category) {
        pills.push(`<span class="chip">${escapeHtml(category)}</span>`);
    }
    (tags || []).forEach((tag) => pills.push(`<span>${escapeHtml(tag)}</span>`));
    container.innerHTML = pills.join("");
}

function renderBlogDetail() {
    const params = new URLSearchParams(window.location.search);
    const slug = params.get("slug");
    const article = manifest.blogs.find((item) => item.slug === slug);

    const titleTarget = document.getElementById("detail-title");
    const barTitle = document.getElementById("detail-bar-title");
    const dateTarget = document.getElementById("detail-date");
    const tagsTarget = document.getElementById("detail-tags");
    const markdownTarget = document.getElementById("detail-markdown");
    const cover = document.getElementById("detail-cover");
    const coverImage = document.getElementById("detail-cover-image");
    const consoleLink = document.getElementById("detail-console-link");

    if (!article) {
        document.title = "Article Not Found | AzathothLXL";
        titleTarget.textContent = "Signal not found";
        if (barTitle) barTitle.textContent = "NOT FOUND";
        dateTarget.textContent = "NOT FOUND";
        markdownTarget.innerHTML = "<p>这篇文章暂时不可访问，请返回控制台查看已有内容。</p>";
        renderTagPills(tagsTarget, []);
        return;
    }

    const articleUrl = `${SITE_URL}/blog.html?slug=${encodeURIComponent(article.slug)}`;
    updatePageMeta({
        title: `${article.title} | AzathothLXL`,
        description: article.summary || "AzathothLXL 的技术文章。",
        url: articleUrl,
        image: article.coverImage || "src/pictures/avatar.png"
    });
    titleTarget.textContent = article.title;
    if (barTitle) barTitle.textContent = article.title;
    dateTarget.textContent = formatDate(article.date);
    renderTagPills(tagsTarget, article.tags, article.category);
    fillArticleBody(markdownTarget, article);

    if (consoleLink) {
        consoleLink.href = `./index.html?article=${encodeURIComponent(article.slug)}`;
    }

    if (!articleCoverDuplicatesBody(article)) {
        cover.hidden = false;
        coverImage.src = article.coverImage;
        coverImage.alt = article.title;
    }
}

/* =====================================================================
   Pointer FX — lock-on brackets, click pulses and the window field.
   Mouse/pen only and purely decorative (aria-hidden, no pointer events).
   ===================================================================== */

const LOCK_TARGETS = [
    "a[href]",
    "button:not(:disabled)",
    "summary",
    "select",
    "label[for]",
    "[role='button']",
    "input:not([type='hidden']):not(:disabled)",
    "textarea",
    ".zoomable"
].join(", ");

function setupPointerFx() {
    const layer = document.createElement("div");
    layer.className = "pointer-fx";
    layer.setAttribute("aria-hidden", "true");
    layer.innerHTML = '<div class="pfx-lock"><i></i><i></i><i></i><i></i></div>';
    document.body.appendChild(layer);
    const lock = layer.firstElementChild;

    const LOCK_PAD = 4;
    const LOCK_MIN = 18;
    const box = { x: 0, y: 0, w: 0, h: 0, o: 0 };
    const pointer = { x: 0, y: 0, inside: false };
    let target = null;
    let clipHost = null;
    let fxHost = null;
    let fxLayers = [];
    let frame = 0;
    // Keep ticking (and re-hit-testing) briefly after events that can move things under a still pointer.
    let liveUntil = 0;
    let hitTestUntil = 0;

    const motionOn = () => prefs.get("motion");

    const schedule = () => {
        if (!frame) {
            frame = window.requestAnimationFrame(tick);
        }
    };

    const bump = (hitTest) => {
        const now = performance.now();
        liveUntil = now + 420;
        if (hitTest) {
            hitTestUntil = now + 450;
        }
        schedule();
    };

    const resolveTarget = (element) => {
        if (!element || !motionOn() || element.closest(".boot, .hud-window.is-dragging")) {
            return null;
        }
        return element.closest(LOCK_TARGETS);
    };

    const setTarget = (next) => {
        if (next === target) {
            return;
        }
        if (next && box.o < 0.05) {
            // Acquire from the pointer itself so the brackets "open" out of the cursor.
            box.x = pointer.x;
            box.y = pointer.y;
            box.w = 0;
            box.h = 0;
        }
        target = next;
        clipHost = next ? next.closest(".win-body, .taskbar") : null;
        lock.classList.remove("is-press");
    };

    const setFxHost = (element) => {
        const host = element ? element.closest(".hud-window, .detail-frame") : null;
        if (host === fxHost) {
            return;
        }
        fxLayers.forEach((node) => node.classList.remove("is-on"));
        fxHost = host;
        fxLayers = host ? Array.from(host.querySelectorAll(":scope > .win-fx, :scope > .win-fx-hud")) : [];
        fxLayers.forEach((node) => node.classList.add("is-on"));
    };

    const lockRect = () => {
        let rect = target.getBoundingClientRect();
        const pieces = target.getClientRects();
        if (pieces.length > 1) {
            // Wrapped inline links: lock onto the line fragment under the pointer.
            for (const piece of pieces) {
                if (pointer.x >= piece.left && pointer.x <= piece.right && pointer.y >= piece.top && pointer.y <= piece.bottom) {
                    rect = piece;
                    break;
                }
            }
        }

        let { left, top, right, bottom } = rect;
        if (clipHost) {
            const clip = clipHost.getBoundingClientRect();
            left = Math.max(left, clip.left);
            top = Math.max(top, clip.top);
            right = Math.min(right, clip.right);
            bottom = Math.min(bottom, clip.bottom);
        }
        if (right - left < 2 || bottom - top < 2) {
            return null;
        }

        const w = Math.max(LOCK_MIN, right - left + LOCK_PAD * 2);
        const h = Math.max(LOCK_MIN, bottom - top + LOCK_PAD * 2);
        return { x: (left + right - w) / 2, y: (top + bottom - h) / 2, w, h, o: 1 };
    };

    function tick(now) {
        frame = 0;

        if (pointer.inside && now < hitTestUntil) {
            const element = document.elementFromPoint(pointer.x, pointer.y);
            setTarget(resolveTarget(element));
            setFxHost(element);
        }

        if (fxHost) {
            const rect = fxHost.getBoundingClientRect();
            const fx = `${Math.round(pointer.x - rect.left)}px`;
            const fy = `${Math.round(pointer.y - rect.top)}px`;
            fxLayers.forEach((node) => {
                node.style.setProperty("--fx-x", fx);
                node.style.setProperty("--fx-y", fy);
            });
        }

        if (target && (!target.isConnected || !motionOn())) {
            setTarget(null);
        }
        const goal = (target && lockRect()) || { x: pointer.x, y: pointer.y, w: 0, h: 0, o: 0 };

        let settled = true;
        ["x", "y", "w", "h", "o"].forEach((key) => {
            const delta = goal[key] - box[key];
            if (Math.abs(delta) > (key === "o" ? 0.01 : 0.3)) {
                box[key] += delta * 0.3;
                settled = false;
            } else {
                box[key] = goal[key];
            }
        });

        lock.style.transform = `translate3d(${box.x.toFixed(1)}px, ${box.y.toFixed(1)}px, 0)`;
        lock.style.width = `${box.w.toFixed(1)}px`;
        lock.style.height = `${box.h.toFixed(1)}px`;
        lock.style.opacity = box.o.toFixed(3);

        if (!settled || now < liveUntil) {
            schedule();
        }
    }

    const spawnPulse = (x, y) => {
        const pulse = document.createElement("span");
        pulse.className = "pfx-pulse";
        pulse.style.left = `${x}px`;
        pulse.style.top = `${y}px`;
        layer.appendChild(pulse);
        window.setTimeout(() => pulse.remove(), 700);
    };

    document.addEventListener("pointermove", (event) => {
        if (event.pointerType === "touch") {
            return;
        }
        pointer.x = event.clientX;
        pointer.y = event.clientY;
        pointer.inside = true;
        // During a captured window drag the target is the title bar, which keeps the field on that window.
        const element = event.target instanceof Element ? event.target : null;
        setTarget(resolveTarget(element));
        setFxHost(element);
        bump(false);
    }, { passive: true });

    document.addEventListener("pointerdown", (event) => {
        if (event.pointerType === "touch" || event.button !== 0) {
            return;
        }
        if (target) {
            lock.classList.add("is-press");
        }
        if (motionOn()) {
            spawnPulse(event.clientX, event.clientY);
        }
    }, { passive: true });

    document.addEventListener("pointerup", () => lock.classList.remove("is-press"), { passive: true });

    document.addEventListener("pointerout", (event) => {
        if (event.relatedTarget || event.pointerType === "touch") {
            return;
        }
        pointer.inside = false;
        setTarget(null);
        setFxHost(null);
        bump(false);
    }, { passive: true });

    // Windows opening/closing, scrolling and resizing all change what sits under a still pointer.
    const rehit = () => {
        if (pointer.inside) {
            bump(true);
        }
    };
    document.addEventListener("click", rehit, { capture: true, passive: true });
    document.addEventListener("keydown", rehit, { capture: true, passive: true });
    document.addEventListener("scroll", rehit, { capture: true, passive: true });
    window.addEventListener("resize", rehit, { passive: true });
    prefs.onChange(() => bump(true));
}

/* =====================================================================
   Boot
   ===================================================================== */

setupImageFullscreen();
setupResumeDownload();
setupPointerFx();

if (pageType === "home") {
    initHud();
}

if (pageType === "blog-detail") {
    renderBlogDetail();
}
