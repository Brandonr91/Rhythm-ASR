import React from "react";

function renderInline(
  text: string,
  keyPrefix: string,
  onJumpTimestamp?: (ts: string) => void
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^)\s]+\)|\[\d{2}:\d{2}:\d{2}\])/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let part = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }
    const token = match[0];
    const k = `${keyPrefix}-${part++}`;
    if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={k}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={k}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(<code key={k}>{token.slice(1, -1)}</code>);
    } else if (/^\[\d{2}:\d{2}:\d{2}\]$/.test(token)) {
      if (onJumpTimestamp) {
        nodes.push(
          <button
            key={k}
            type="button"
            className="md-ts-btn tabular"
            title={`Jump to ${token} in Transcript`}
            onClick={() => onJumpTimestamp(token)}
          >
            {token}
          </button>
        );
      } else {
        nodes.push(
          <span key={k} className="tabular">
            {token}
          </span>
        );
      }
    } else if (token.startsWith("[")) {
      const m = /^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/.exec(token);
      if (m) {
        nodes.push(
          <a key={k} href={m[2]} target="_blank" rel="noopener noreferrer">
            {m[1]}
          </a>
        );
      } else {
        nodes.push(token);
      }
    }
    lastIdx = match.index + token.length;
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }
  return nodes;
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function isTableDivider(line: string): boolean {
  return /^\|?[\s:-]+\|[\s|:-]*$/.test(line.trim());
}

/**
 * Pure React-element Markdown renderer (zero dangerouslySetInnerHTML, XSS-safe).
 * Supports headings, GFM tables, lists, blockquotes, fenced code blocks, and inline styles.
 */
export const MarkdownView = React.memo(function MarkdownView({
  markdown,
  onJumpTimestamp,
}: {
  markdown: string;
  onJumpTimestamp?: (ts: string) => void;
}): React.ReactElement {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let blockId = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre key={`b-${blockId++}`} className="md-pre">
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      continue;
    }

    // Headings
    const hMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      const level = hMatch[1].length;
      const content = renderInline(hMatch[2], `h-${blockId}`, onJumpTimestamp);
      if (level === 1) {
        blocks.push(<h2 key={`b-${blockId++}`} className="md-h1">{content}</h2>);
      } else if (level === 2) {
        blocks.push(<h3 key={`b-${blockId++}`} className="md-h2">{content}</h3>);
      } else {
        blocks.push(<h4 key={`b-${blockId++}`} className="md-h3">{content}</h4>);
      }
      i += 1;
      continue;
    }

    // GFM Table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const headers = splitTableRow(raw);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const k = `t-${blockId++}`;
      blocks.push(
        <div key={k} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((h, ci) => (
                  <th key={`${k}-h-${ci}`}>{renderInline(h, `${k}-h-${ci}`, onJumpTimestamp)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={`${k}-r-${ri}`}>
                  {headers.map((_, ci) => (
                    <td key={`${k}-r-${ri}-c-${ci}`}>
                      {renderInline(r[ci] ?? "", `${k}-r-${ri}-c-${ci}`, onJumpTimestamp)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Blockquote
    if (trimmed.startsWith("> ")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        quoteLines.push(lines[i].trim().slice(2));
        i += 1;
      }
      blocks.push(
        <blockquote key={`b-${blockId++}`} className="md-quote">
          {renderInline(quoteLines.join(" "), `q-${blockId}`, onJumpTimestamp)}
        </blockquote>
      );
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*+]\s+/, ""));
        i += 1;
      }
      const k = `ul-${blockId++}`;
      blocks.push(
        <ul key={k} className="md-list">
          {items.map((it, idx) => (
            <li key={`${k}-${idx}`}>{renderInline(it, `${k}-${idx}`, onJumpTimestamp)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      const k = `ol-${blockId++}`;
      blocks.push(
        <ol key={k} className="md-list">
          {items.map((it, idx) => (
            <li key={`${k}-${idx}`}>{renderInline(it, `${k}-${idx}`, onJumpTimestamp)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
      blocks.push(<hr key={`b-${blockId++}`} className="md-hr" />);
      i += 1;
      continue;
    }

    // Paragraph
    const para: string[] = [trimmed];
    i += 1;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,3}\s|[-*+]\s|\d+\.\s|>\s|```)/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1]))
    ) {
      para.push(lines[i].trim());
      i += 1;
    }
    blocks.push(
      <p key={`b-${blockId++}`} className="md-p">
        {renderInline(para.join(" "), `p-${blockId}`, onJumpTimestamp)}
      </p>
    );
  }

  return <div className="md-root">{blocks}</div>;
});
