import { useState, useRef, useEffect } from 'react'
import { Copy, Check } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './Message.css'

const CopyButton = ({ text }) => {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch (err) {
      console.error('Failed to copy:', err)
    }
  }

  return (
    <button
      className="btn btn-sm border-0 align-self-end copy-btn"
      onClick={handleCopy}
      title="Copy message"
    >
      {copied ? <Check size={16} className="text-success" /> : <Copy size={16} />}
    </button>
  )
}

const SourceCitation = ({ source, index }) => {
  const [showTooltip, setShowTooltip] = useState(false)
  const [position, setPosition] = useState({ top: 0, left: 0, isAbove: true })
  const spanRef = useRef(null)

  // Calculate position only when showing
  useEffect(() => {
    if (showTooltip && spanRef.current) {
      const rect = spanRef.current.getBoundingClientRect()
      const tooltipHeight = 200 // Est. max height
      const spaceAbove = rect.top
      const spaceBelow = window.innerHeight - rect.bottom
      
      // Eviter source cachée on hover
      const isAbove = spaceAbove > spaceBelow && spaceAbove > tooltipHeight

      setPosition({
        top: isAbove ? rect.top : rect.bottom,
        left: rect.left + rect.width / 2,
        isAbove
      })
    }
  }, [showTooltip])

  return (
    <>
      <span
        ref={spanRef}
        className="source-reference"
        onMouseEnter={() => setShowTooltip(true)}
        onMouseLeave={() => setShowTooltip(false)}
      >
        [{index + 1}]
      </span>

      {showTooltip && (
        <div 
          className="source-tooltip"
          style={{
            top: `${position.top}px`,
            left: `${position.left}px`,
            transform: position.isAbove 
              ? 'translate(-50%, -100%)' 
              : 'translate(-50%, 8px)',
            position: 'fixed',
            zIndex: 1000
          }}
        >
          <div className="source-header">
            <strong>{source.Filename}</strong>
            <span className="source-page">Page {source.Page}</span>
          </div>
          <div className="source-content">
            {source.Content}
          </div>
        </div>
      )}
    </>
  )
}

const BotMessageContent = ({ text, sources }) => (
  <div className="bot-message-text">
    <ReactMarkdown remarkPlugins={[remarkGfm]}>
      {text}
    </ReactMarkdown>
    
    {sources?.length > 0 && (
      <div className="sources-footer">
        {sources.map((source, idx) => (
          <SourceCitation key={idx} source={source} index={idx} />
        ))}
      </div>
    )}
  </div>
)

export default function Message({ message }) {
  const isUser = message.sender === 'user'
  
  const wrapperClass = isUser ? 'justify-content-end' : 'justify-content-start'
  const bubbleClass = isUser ? 'bg-primary text-white' : 'bg-light text-dark'

  return (
    <div className={`d-flex gap-2 message-wrapper ${wrapperClass}`}>
      <div className={`message-content rounded-3 p-3 ${bubbleClass}`} style={{ maxWidth: '70%' }}>
        {isUser ? (
          <p className="mb-0">{message.text}</p>
        ) : (
          <BotMessageContent text={message.text} sources={message.sources} />
        )}
      </div>

      {!isUser && <CopyButton text={message.text} />}
    </div>
  )
}