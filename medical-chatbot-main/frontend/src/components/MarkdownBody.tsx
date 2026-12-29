import React from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { SourceItem } from "../types/api";

export interface CiteClickTarget {
  page?: number;
  sourceIndex?: number;
}

const CITATION_REGEX = /(\[(?:p\.?\s*\d+(?:\s*,\s*(?:p\.?\s*)?\d+)*|S\d+(?:\s*,\s*S?\d+)*)\])/gi;

function shortenInlineLabel(label: string): string {
  if (label.length <= 28) return label;
  return `${label.slice(0, 26).trim()}…`;
}

function renderCitationsInText(
  text: string,
  sources?: SourceItem[],
  onCiteClick?: (target: CiteClickTarget) => void,
): React.ReactNode {
  const parts = text.split(CITATION_REGEX);
  if (parts.length === 1) return text;
  return parts.map((part, idx) => {
    if (/^\[p\.?\s*\d+(?:\s*,\s*(?:p\.?\s*)?\d+)*\]$/i.test(part)) {
      const pageNums = Array.from(new Set(part.match(/\d+/g) ?? []));
      return (
        <React.Fragment key={`cite-group-${idx}`}>
          {pageNums.map((pageNum, pIdx) => (
            <React.Fragment key={`cite-${idx}-${pIdx}`}>
              {pIdx > 0 && " "}
              <button
                type="button"
                onClick={() => onCiteClick?.({ page: Number(pageNum) })}
                title={`Inspect evidence on page ${pageNum}`}
                className="cite-badge cursor-pointer hover:opacity-80"
              >
                p. {pageNum}
              </button>
            </React.Fragment>
          ))}
        </React.Fragment>
      );
    }

    if (/^\[S\d+(?:\s*,\s*S?\d+)*\]$/i.test(part)) {
      const srcNums = Array.from(new Set(part.match(/\d+/g) ?? []));
      return (
        <React.Fragment key={`src-group-${idx}`}>
          {srcNums.map((numStr, sIdx) => {
            const sourceIndex = Number(numStr) - 1;
            const matched = sources?.[sourceIndex];
            const fullLabel =
              matched?.display_label ||
              (matched ? `${matched.source}${matched.page !== "" ? ` · p. ${matched.page}` : ""}` : `S${numStr}`);
            const shortLabel = shortenInlineLabel(fullLabel);
            return (
              <React.Fragment key={`src-${idx}-${sIdx}`}>
                {sIdx > 0 && " "}
                <button
                  type="button"
                  onClick={() => onCiteClick?.({ sourceIndex })}
                  title={`Inspect ${fullLabel}`}
                  className="cite-badge cursor-pointer hover:opacity-80"
                >
                  {shortLabel}
                </button>
              </React.Fragment>
            );
          })}
        </React.Fragment>
      );
    }

    return <React.Fragment key={`txt-${idx}`}>{part}</React.Fragment>;
  });
}

function decorateChildren(
  children: React.ReactNode,
  sources?: SourceItem[],
  onCiteClick?: (target: CiteClickTarget) => void,
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      return renderCitationsInText(child, sources, onCiteClick);
    }
    if (React.isValidElement<{ children?: React.ReactNode }>(child) && child.props.children) {
      return React.cloneElement(child, {
        children: decorateChildren(child.props.children, sources, onCiteClick),
      });
    }
    return child;
  });
}

interface MarkdownBodyProps {
  content: string;
  sources?: SourceItem[];
  onCiteClick?: (target: CiteClickTarget) => void;
}

export function MarkdownBody({ content, sources, onCiteClick }: MarkdownBodyProps) {
  return (
    <div className="prose-clinical text-[0.94rem] text-ink">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p>{decorateChildren(children, sources, onCiteClick)}</p>,
          li: ({ children }) => <li>{decorateChildren(children, sources, onCiteClick)}</li>,
          blockquote: ({ children }) => (
            <blockquote>{decorateChildren(children, sources, onCiteClick)}</blockquote>
          ),
          td: ({ children }) => <td>{decorateChildren(children, sources, onCiteClick)}</td>,
        }}
      >
        {content}
      </Markdown>
    </div>
  );
}
