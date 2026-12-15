import { Children, cloneElement, isValidElement, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

import type { CitationItem } from '@/types/chat';

interface MarkdownAnswerProps {
  content: string;
  citations: CitationItem[];
  onSelectCitation: (citation: CitationItem) => void;
}

const SAFE_URL_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);

function sanitizeUrl(url: string): string {
  const trimmed = url.trim();
  if (!trimmed) {
    return '#';
  }
  if (trimmed.startsWith('#') || trimmed.startsWith('/')) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    return SAFE_URL_PROTOCOLS.has(parsed.protocol) ? trimmed : '#';
  } catch {
    return '#';
  }
}

const CITATION_TOKEN_RE = /(\[\d+\])/g;

function renderTextWithCitations(
  text: string,
  citationMap: Map<number, CitationItem>,
  onSelectCitation: (citation: CitationItem) => void,
): ReactNode {
  if (!text.includes('[')) {
    return text;
  }
  const parts = text.split(CITATION_TOKEN_RE);
  if (parts.length === 1) {
    return text;
  }

  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const citationId = Number(match[1]);
      const citation = citationMap.get(citationId);
      if (citation) {
        return (
          <button
            key={`cit-${String(index)}-${String(citationId)}`}
            type="button"
            onClick={() => {
              onSelectCitation(citation);
            }}
            aria-label={`Inspect citation ${String(citationId)}: ${citation.document_name}`}
            data-testid={`citation-badge-${String(citationId)}`}
            className="mx-0.5 inline-flex items-center rounded bg-primary/15 px-1.5 py-0.5 align-baseline text-[11px] font-semibold text-primary transition-colors hover:bg-primary/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring cursor-pointer"
          >
            [{citationId}]
          </button>
        );
      }
    }
    return part;
  });
}

function decorateChildren(
  children: ReactNode,
  citationMap: Map<number, CitationItem>,
  onSelectCitation: (citation: CitationItem) => void,
): ReactNode {
  return Children.map(children, (child) => {
    if (typeof child === 'string') {
      return renderTextWithCitations(child, citationMap, onSelectCitation);
    }
    if (isValidElement<{ children?: ReactNode }>(child)) {
      const tag = typeof child.type === 'string' ? child.type : '';
      if (tag === 'code' || tag === 'pre') {
        return child;
      }
      if (child.props.children !== undefined) {
        return cloneElement(child, {
          children: decorateChildren(child.props.children, citationMap, onSelectCitation),
        });
      }
    }
    return child;
  });
}

export function MarkdownAnswer({ content, citations, onSelectCitation }: MarkdownAnswerProps) {
  const citationMap = new Map<number, CitationItem>(
    citations.map((item) => [item.citation_id, item]),
  );

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-foreground">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        urlTransform={sanitizeUrl}
        components={{
          p: ({ children }) => (
            <p className="leading-relaxed">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </p>
          ),
          li: ({ children }) => (
            <li className="leading-relaxed">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </li>
          ),
          h1: ({ children }) => (
            <h1 className="text-base font-bold text-foreground">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </h1>
          ),
          h2: ({ children }) => (
            <h2 className="text-sm font-bold text-foreground">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </h2>
          ),
          h3: ({ children }) => (
            <h3 className="text-sm font-semibold text-foreground">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </h3>
          ),
          ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-primary/50 pl-3 text-muted-foreground italic">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </blockquote>
          ),
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-primary underline underline-offset-2 hover:text-primary/80"
            >
              {children}
            </a>
          ),
          pre: ({ children }) => (
            <pre className="overflow-x-auto rounded-lg border border-border bg-muted/70 p-3 font-mono text-xs text-foreground">
              {children}
            </pre>
          ),
          code: ({ className, children }) => {
            const isBlock = Boolean(className?.includes('language-'));
            if (isBlock) {
              return <code className="font-mono text-xs">{children}</code>;
            }
            return (
              <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs text-foreground">
                {children}
              </code>
            );
          },
          table: ({ children }) => (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse border border-border text-xs">
                {children}
              </table>
            </div>
          ),
          th: ({ children }) => (
            <th className="border border-border bg-muted/60 px-2.5 py-1.5 text-left font-semibold">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </th>
          ),
          td: ({ children }) => (
            <td className="border border-border px-2.5 py-1.5">
              {decorateChildren(children, citationMap, onSelectCitation)}
            </td>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
