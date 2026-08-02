import { useState, useEffect, useRef } from "react";
import "./App.css";

const API_BASE = "http://localhost:8000";

function Citation({ number, source, expanded, onToggle }) {
  return (
    <span className="citation-wrap">
      <button className="citation-tab" onClick={onToggle}>
        {number}
      </button>
      {expanded && (
        <span className="citation-card">
          <span className="citation-card-head">
            {source.filename} · p.{source.page}
          </span>
          <span className="citation-card-body">{source.excerpt}</span>
        </span>
      )}
    </span>
  );
}

function renderAnswerWithCitations(turnIndex, text, sources, expandedCitation, onToggle) {
  const parts = text.split(/(\[Source \d+\])/g);
  return parts.map((part, i) => {
    const match = part.match(/\[Source (\d+)\]/);
    if (match) {
      const num = parseInt(match[1], 10);
      const source = sources.find((s) => s.source_number === num);
      if (!source) return <span key={i}>{part}</span>;
      // Unique per rendered instance (turn + position), not per source number,
      // so clicking one [1] doesn't expand every other [1] in the answer.
      const instanceKey = `${turnIndex}-${i}`;
      return (
        <Citation
          key={i}
          number={num}
          source={source}
          expanded={expandedCitation === instanceKey}
          onToggle={() => onToggle(instanceKey)}
        />
      );
    }
    return <span key={i}>{part}</span>;
  });
}

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [thread, setThread] = useState([]); // {question, answer, sources}
  const [expandedCitation, setExpandedCitation] = useState(null);
  const [serverStatus, setServerStatus] = useState("checking");
  const fileInputRef = useRef(null);

  useEffect(() => {
    checkHealth();
    fetchDocuments();
  }, []);

  async function checkHealth() {
    try {
      const res = await fetch(`${API_BASE}/health`);
      const data = await res.json();
      setServerStatus(data.groq_configured ? "ready" : "no-key");
    } catch {
      setServerStatus("offline");
    }
  }

  async function fetchDocuments() {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      const data = await res.json();
      setDocuments(data);
    } catch {
      // server offline; shelf just stays empty
    }
  }

  async function handleUpload(e) {
    const file = e.target.files[0];
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }
      await fetchDocuments();
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDelete(docId) {
    await fetch(`${API_BASE}/documents/${docId}`, { method: "DELETE" });
    fetchDocuments();
  }

  async function handleAsk(e) {
    e.preventDefault();
    if (!question.trim() || asking) return;
    const q = question.trim();
    setQuestion("");
    setAsking(true);
    setExpandedCitation(null);

    // Conversation memory: send prior turns so follow-ups like
    // "what about the second point?" can be understood by the model.
    const history = thread.flatMap((t) => [
      { role: "user", content: t.question },
      { role: "assistant", content: t.answer },
    ]);

    // Add a placeholder turn we'll fill in as tokens stream in.
    setThread((t) => [...t, { question: q, answer: "", sources: [], streaming: true }]);

    try {
      const res = await fetch(`${API_BASE}/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: 4, history }),
      });
      if (!res.ok || !res.body) throw new Error("Stream request failed");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE frames are separated by a blank line
        let frameEnd;
        while ((frameEnd = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, frameEnd);
          buffer = buffer.slice(frameEnd + 2);

          const eventMatch = frame.match(/^event: (\w+)/m);
          const dataMatch = frame.match(/^data: (.*)$/m);
          if (!eventMatch || !dataMatch) continue;
          const eventType = eventMatch[1];
          const data = JSON.parse(dataMatch[1]);

          if (eventType === "sources") {
            setThread((t) => {
              const copy = [...t];
              copy[copy.length - 1] = { ...copy[copy.length - 1], sources: data.sources };
              return copy;
            });
          } else if (eventType === "token") {
            setThread((t) => {
              const copy = [...t];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, answer: last.answer + data.text };
              return copy;
            });
          } else if (eventType === "done") {
            setThread((t) => {
              const copy = [...t];
              copy[copy.length - 1] = { ...copy[copy.length - 1], streaming: false };
              return copy;
            });
          }
        }
      }
    } catch (err) {
      setThread((t) => {
        const copy = [...t];
        copy[copy.length - 1] = {
          ...copy[copy.length - 1],
          answer: "The request failed. Is the backend running?",
          streaming: false,
        };
        return copy;
      });
    } finally {
      setAsking(false);
    }
  }

  return (
    <div className="app">
      <aside className="shelf">
        <div className="shelf-header">
          <h1>Archive</h1>
          <p className="tagline">Document Q&amp;A, grounded in your sources</p>
        </div>

        <label className="upload-btn">
          {uploading ? "Indexing…" : "+ Add a document"}
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={handleUpload}
            disabled={uploading}
            hidden
          />
        </label>
        {uploadError && <p className="upload-error">{uploadError}</p>}

        <div className="shelf-list">
          {documents.length === 0 && (
            <p className="shelf-empty">No documents yet. Add a PDF, Word doc, or text file to begin.</p>
          )}
          {documents.map((doc) => (
            <div className="shelf-item" key={doc.document_id}>
              <div className="shelf-item-main">
                <span className="shelf-item-name">{doc.filename}</span>
                <span className="shelf-item-meta">{doc.chunks} indexed passages</span>
              </div>
              <button className="shelf-item-remove" onClick={() => handleDelete(doc.document_id)} title="Remove">
                ×
              </button>
            </div>
          ))}
        </div>

        <div className={`status-pill status-${serverStatus}`}>
          {serverStatus === "ready" && "● Backend connected"}
          {serverStatus === "no-key" && "● Backend running — add GROQ_API_KEY"}
          {serverStatus === "offline" && "● Backend offline"}
          {serverStatus === "checking" && "● Checking…"}
        </div>
      </aside>

      <main className="reading-pane">
        <div className="thread">
          <div className="turn turn-greeting">
            <span className="greeting-label">Archive</span>
            <div className="turn-answer">
              {documents.length === 0
                ? "Hi! Add a PDF, Word doc, or text file to the shelf on the left, then ask me anything about it — I'll answer using only what's in your documents, with citations you can check."
                : "Hi! Ask me anything about the documents on your shelf. I'll cite the exact page each answer comes from — click a number to see the excerpt."}
            </div>
          </div>
          {thread.map((turn, i) => (
            <div className="turn" key={i}>
              <p className="turn-question">{turn.question}</p>
              <div className="turn-answer">
                {renderAnswerWithCitations(i, turn.answer, turn.sources, expandedCitation, (key) =>
                  setExpandedCitation(expandedCitation === key ? null : key)
                )}
                {turn.streaming && <span className="typing-cursor" />}
              </div>
            </div>
          ))}
        </div>

        <form className="ask-form" onSubmit={handleAsk}>
          <input
            type="text"
            placeholder="Ask about your documents…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={asking}
          />
          <button type="submit" disabled={asking || !question.trim()}>
            Ask
          </button>
        </form>
      </main>
    </div>
  );
}