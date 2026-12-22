import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";

const rootDir = process.cwd();
const outputFile = path.join(rootDir, "content-manifest.js");
// Each article's Markdown body is emitted next to its source (blogs/<Post Name>/content.js)
// and loaded on demand, so the manifest the home page loads stays small.
const BLOG_BODY_FILE = "content.js";
const siteUrl = "https://knight46.github.io";
const rssFile = path.join(rootDir, "rss.xml");
const sitemapFile = path.join(rootDir, "sitemap.xml");
const robotsFile = path.join(rootDir, "robots.txt");
const htmlFiles = ["index.html", "blog.html"].map((fileName) => path.join(rootDir, fileName));

const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif"]);

async function getDirectories(baseDir) {
    try {
        const entries = await fs.readdir(baseDir, { withFileTypes: true });
        return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name);
    } catch {
        return [];
    }
}

function parseFrontMatter(markdown) {
    if (!markdown.startsWith("---\n")) {
        return {
            attributes: {},
            body: markdown
        };
    }

    const closingIndex = markdown.indexOf("\n---\n", 4);
    if (closingIndex === -1) {
        return {
            attributes: {},
            body: markdown
        };
    }

    const rawFrontMatter = markdown.slice(4, closingIndex).trim();
    const body = markdown.slice(closingIndex + 5).trim();
    const attributes = {};

    rawFrontMatter.split(/\r?\n/).forEach((line) => {
        const separatorIndex = line.indexOf(":");
        if (separatorIndex === -1) {
            return;
        }

        const key = line.slice(0, separatorIndex).trim();
        const value = line.slice(separatorIndex + 1).trim();
        attributes[key] = value;
    });

    return {
        attributes,
        body
    };
}

function toUrlPath(filePath) {
    const relativePath = path.relative(rootDir, filePath);
    return relativePath
        .split(path.sep)
        .map((segment) => encodeURIComponent(segment))
        .join("/");
}

function normalizeTags(rawTags) {
    if (!rawTags) {
        return [];
    }

    return rawTags
        .split(",")
        .map((tag) => tag.trim())
        .filter(Boolean);
}

function xmlEscape(value) {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&apos;");
}

function sitePath(pathname = "") {
    return `${siteUrl}/${pathname.replace(/^\/+/, "")}`;
}

function blogUrl(blog) {
    return sitePath(`blog.html?slug=${encodeURIComponent(blog.slug)}`);
}

function stripMarkdown(markdown) {
    return markdown
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/!\[[^\]]*\]\([^)]+\)/g, " ")
        .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
        .replace(/^#{1,6}\s+/gm, "")
        .replace(/^>\s?/gm, "")
        .replace(/^[-*+]\s+/gm, "")
        .replace(/^\d+\.\s+/gm, "")
        .replace(/[*_~]/g, "")
        .replace(/\r?\n+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}

function extractSummary(markdown, fallbackTitle) {
    const cleaned = stripMarkdown(markdown);
    if (!cleaned) {
        return `${fallbackTitle} 的内容预览将在这里显示。`;
    }

    return cleaned.length > 120 ? `${cleaned.slice(0, 117)}...` : cleaned;
}

function rewriteRelativeMarkdownPaths(markdown, folderPath) {
    return markdown.replace(/(!?\[[^\]]*\]\()([^)]+)(\))/g, (match, prefix, target, suffix) => {
        const value = target.trim();
        if (
            value.startsWith("http://") ||
            value.startsWith("https://") ||
            value.startsWith("mailto:") ||
            value.startsWith("#") ||
            value.startsWith("/")
        ) {
            return match;
        }

        const absoluteTarget = path.resolve(folderPath, value);
        return `${prefix}${toUrlPath(absoluteTarget)}${suffix}`;
    });
}

function extractFirstMarkdownImage(markdown) {
    const match = markdown.match(/!\[[^\]]*\]\(([^)]+)\)/);
    return match?.[1] || "";
}

function safeDecode(value) {
    try {
        return decodeURIComponent(value);
    } catch {
        return value;
    }
}

// Same estimate as readingStats() in script.js: CJK characters + Latin words, code and images excluded.
function readingMinutes(markdown) {
    const text = String(markdown || "")
        .replace(/```[\s\S]*?```/g, " ")
        .replace(/!\[[^\]]*\]\([^)]*\)/g, " ");
    const cjk = (text.match(/[\u3400-\u9fff]/g) || []).length;
    const words = (text.replace(/[\u3400-\u9fff]/g, " ").match(/[A-Za-z0-9_]+/g) || []).length;
    return Math.max(1, Math.round(cjk / 400 + words / 230));
}

function contentHash(value) {
    return createHash("sha1").update(value).digest("hex").slice(0, 10);
}

// Registers one article body; the page injects this script only when the article is opened.
function buildBlogBody(blog) {
    return `(window.CONTENT_POSTS = window.CONTENT_POSTS || {})[${JSON.stringify(blog.slug)}] = ${JSON.stringify({ markdown: blog.markdown })};\n`;
}

async function readBlog(folderName) {
    const folderPath = path.join(rootDir, "blogs", folderName);
    const entries = await fs.readdir(folderPath, { withFileTypes: true });
    const markdownEntry = entries.find((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".md"));
    const picDir = entries.find((entry) => entry.isDirectory() && entry.name === "pic");

    if (!markdownEntry) {
        return null;
    }

    const markdownPath = path.join(folderPath, markdownEntry.name);
    const rawMarkdown = await fs.readFile(markdownPath, "utf8");
    const { attributes, body } = parseFrontMatter(rawMarkdown);
    const content = rewriteRelativeMarkdownPaths(body, folderPath);

    const firstImage = extractFirstMarkdownImage(content);
    let coverImage = firstImage;
    if (picDir) {
        const picEntries = await fs.readdir(path.join(folderPath, picDir.name), { withFileTypes: true });
        const imageEntry = picEntries.find(
            (entry) => entry.isFile() && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())
        );
        if (!coverImage && imageEntry) {
            coverImage = toUrlPath(path.join(folderPath, picDir.name, imageEntry.name));
        }
    }

    return {
        slug: folderName,
        title: attributes.title || folderName,
        date: attributes.date || new Date().toISOString().slice(0, 10),
        category: attributes.category || "未分类",
        summary: attributes.summary || extractSummary(content, folderName),
        tags: normalizeTags(attributes.tags),
        coverImage,
        // True when the cover is just the body's first figure, so readers don't see it twice.
        coverInBody: !coverImage || safeDecode(firstImage) === safeDecode(coverImage),
        readingMinutes: readingMinutes(content),
        content: `${toUrlPath(path.join(folderPath, BLOG_BODY_FILE))}?v=${contentHash(content)}`,
        bodyPath: path.join(folderPath, BLOG_BODY_FILE),
        markdown: content
    };
}

async function readAlbum(folderName) {
    const folderPath = path.join(rootDir, "album", folderName);
    const entries = await fs.readdir(folderPath, { withFileTypes: true });
    const markdownEntry = entries.find((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".md"));
    // Every image in the folder belongs to the set, in natural filename order (2.jpg before 10.jpg).
    const images = entries
        .filter((entry) => entry.isFile() && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))
        .map((entry) => entry.name)
        .sort((left, right) => left.localeCompare(right, "en", { numeric: true }))
        .map((name) => toUrlPath(path.join(folderPath, name)));

    if (!markdownEntry || !images.length) {
        return null;
    }

    const markdownPath = path.join(folderPath, markdownEntry.name);
    const rawMarkdown = await fs.readFile(markdownPath, "utf8");
    const { attributes, body } = parseFrontMatter(rawMarkdown);
    const content = rewriteRelativeMarkdownPaths(body, folderPath);

    return {
        slug: folderName,
        title: attributes.title || folderName,
        date: attributes.date || new Date().toISOString().slice(0, 10),
        summary: attributes.summary || extractSummary(content, folderName),
        tags: normalizeTags(attributes.tags),
        image: images[0],
        images,
        markdown: content
    };
}

function sortByDateDescending(left, right) {
    const leftTime = new Date(left.date).getTime();
    const rightTime = new Date(right.date).getTime();
    return rightTime - leftTime;
}

function buildRss(blogs) {
    const latestDate = blogs[0]?.date || new Date().toISOString().slice(0, 10);
    const items = blogs
        .map((blog) => {
            const url = blogUrl(blog);
            const categories = [blog.category, ...(blog.tags || [])]
                .filter(Boolean)
                .map((tag) => `<category>${xmlEscape(tag)}</category>`)
                .join("");

            return `        <item>
            <title>${xmlEscape(blog.title)}</title>
            <link>${xmlEscape(url)}</link>
            <guid>${xmlEscape(url)}</guid>
            <pubDate>${new Date(blog.date).toUTCString()}</pubDate>
            <description>${xmlEscape(blog.summary)}</description>
            ${categories}
        </item>`;
        })
        .join("\n");

    return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
    <channel>
        <title>AzathothLXL Professional Articles</title>
        <link>${siteUrl}/</link>
        <description>高性能计算、GPU 系统、深度学习系统和相关研究笔记。</description>
        <language>zh-CN</language>
        <lastBuildDate>${new Date(latestDate).toUTCString()}</lastBuildDate>
${items}
    </channel>
</rss>
`;
}

function buildSitemap(blogs) {
    const staticUrls = [
        {
            loc: sitePath(""),
            lastmod: new Date().toISOString().slice(0, 10),
            priority: "1.0"
        }
    ];

    const blogUrls = blogs.map((blog) => ({
        loc: blogUrl(blog),
        lastmod: blog.date,
        priority: "0.8"
    }));

    const urls = [...staticUrls, ...blogUrls]
        .map((entry) => `    <url>
        <loc>${xmlEscape(entry.loc)}</loc>
        <lastmod>${xmlEscape(entry.lastmod)}</lastmod>
        <priority>${entry.priority}</priority>
    </url>`)
        .join("\n");

    return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls}
</urlset>
`;
}

function buildRobots() {
    return `User-agent: *
Allow: /

Sitemap: ${sitePath("sitemap.xml")}
`;
}

function buildAssetVersion(date = new Date()) {
    return date.toISOString().replace(/\D/g, "").slice(0, 14);
}

async function updateAssetVersions(version) {
    await Promise.all(
        htmlFiles.map(async (htmlFile) => {
            const html = await fs.readFile(htmlFile, "utf8");
            const updatedHtml = html
                .replace(/(href="style\.css)(?:\?v=[^"]*)?"/g, `$1?v=${version}"`)
                .replace(/(src="content-manifest\.js)(?:\?v=[^"]*)?"/g, `$1?v=${version}"`)
                .replace(/(src="script\.js)(?:\?v=[^"]*)?"/g, `$1?v=${version}"`);

            await fs.writeFile(htmlFile, updatedHtml, "utf8");
        })
    );
}

async function buildManifest() {
    const blogFolders = await getDirectories(path.join(rootDir, "blogs"));
    const albumFolders = await getDirectories(path.join(rootDir, "album"));

    const blogs = (await Promise.all(blogFolders.map(readBlog))).filter(Boolean).sort(sortByDateDescending);
    const album = (await Promise.all(albumFolders.map(readAlbum))).filter(Boolean).sort(sortByDateDescending);
    const generatedAt = new Date();

    await Promise.all(blogs.map((blog) => fs.writeFile(blog.bodyPath, buildBlogBody(blog), "utf8")));

    // Album notes are a few hundred bytes each, so they stay inline in the manifest.
    const manifest = {
        generatedAt: generatedAt.toISOString(),
        blogs: blogs.map(({ markdown, bodyPath, ...meta }) => meta),
        album
    };

    const output = `window.CONTENT_MANIFEST = ${JSON.stringify(manifest, null, 4)};\n`;
    await fs.writeFile(outputFile, output, "utf8");
    await fs.writeFile(rssFile, buildRss(blogs), "utf8");
    await fs.writeFile(sitemapFile, buildSitemap(blogs), "utf8");
    await fs.writeFile(robotsFile, buildRobots(), "utf8");
    await updateAssetVersions(buildAssetVersion(generatedAt));

    console.log(
        `Generated ${path.basename(outputFile)}, ${blogs.length} article body file(s) (blogs/*/${BLOG_BODY_FILE}), ${path.basename(rssFile)}, ${path.basename(sitemapFile)}, ${path.basename(robotsFile)}, and refreshed asset versions with ${blogs.length} blog(s) and ${album.length} album item(s).`
    );
}

buildManifest().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
