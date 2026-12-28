import React from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

const CITATION_REGEX = /(\[p\.\s*\d+\])/gi;

function renderCitationsInText(text: string): React.ReactNode {
  const parts = text.split(CITATION_REGEX);
  if (parts.length === 1) return text;
  return parts.map((part, idx) => {
    if (/^\[p\.\s*\d+\]$/i.test(part)) {
      const pageNum = part.replace(/[^\d]/g, "");
      return (
        <span key={`cite-${idx}`} className="cite-badge">
          p. {pageNum}
        </span>
      );
    }
    return <React.Fragment key={`txt-${idx}`}>{part}</React.Fragment>;
  });
}

function decorateChildren(children: React.ReactNode): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child === "string") {
      return renderCitationsInText(child);
    }
    if (React.isValidElement<{ children?: React.ReactNode }>(child) && child.props.children) {
      return React.cloneElement(child, {
        children: decorateChildren(child.props.children),
      });
    }
    return child;
  });
}

interface MarkdownBodyProps {
  content: string;
}

export function MarkdownBody({ content }: MarkdownBodyProps) {
  return (
    <div className="prose-clinical text-[0.94rem] text-ink">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p>{decorateChildren(children)}</p>,
          li: ({ children }) => <li>{decorateChildren(children)}</li>,
          blockquote: ({ children }) => <blockquote>{decorateChildren(children)}</blockquote>,
          td: ({ children }) => <td>{decorateChildren(children)}</td>,
        }}
      >
        {content}
      </Markdown>
    </div>
  );
}
