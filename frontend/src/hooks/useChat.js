import { useState, useEffect, useCallback } from 'react'
import { sendMessageToApi, generateSessionId } from '../services/chatApi'

export function useChat() {
  const [conversations, setConversations] = useState([])
  const [currentConvId, setCurrentConvId] = useState(null)
  const [sessionId, setSessionId] = useState(null)

  // Initialize Session
  useEffect(() => {
    const stored = localStorage.getItem('chatSessionId')
    const newId = stored || generateSessionId()
    if (!stored) localStorage.setItem('chatSessionId', newId)
    setSessionId(newId)
  }, [])

  const currentConversation = conversations.find(c => c.id === currentConvId)

  const createNewChat = useCallback(() => {
    const newId = Date.now().toString()
    const newChat = {
      id: newId,
      chatSessionId: generateSessionId(),
      title: 'New Chat',
      messages: [],
      createdAt: new Date(),
    }
    setConversations(prev => [newChat, ...prev])
    setCurrentConvId(newId)
    return newChat // Return for immediate use
  }, [])

  const sendMessage = async (message) => {
    // If no conversation selected, create one first
    let activeConvId = currentConvId
    let activeSessionId = currentConversation?.chatSessionId || sessionId

    if (!activeConvId) {
      const newChat = createNewChat()
      activeConvId = newChat.id
      activeSessionId = newChat.chatSessionId
    }

    // 1. Optimistic UI Update (Add User Message)
    setConversations(prev => prev.map(conv => {
      if (conv.id === activeConvId) {
        return {
          ...conv,
          title: conv.title === 'New Chat' ? message.substring(0, 30) : conv.title,
          messages: [...conv.messages, { id: Date.now().toString(), text: message, sender: 'user' }]
        }
      }
      return conv
    }))

    // 2. API Call
    try {
      const data = await sendMessageToApi(activeSessionId, message)
      
      setConversations(prev => prev.map(conv => {
        if (conv.id === activeConvId) {
          return {
            ...conv,
            messages: [...conv.messages, {
              id: Date.now().toString(),
              text: data.text,
              sender: 'bot',
              sources: data.sources
            }]
          }
        }
        return conv
      }))
    } catch (error) {
      // Error Handling
      setConversations(prev => prev.map(conv => {
        if (conv.id === activeConvId) {
          return {
            ...conv,
            messages: [...conv.messages, {
              id: Date.now().toString(),
              text: `Error: ${error.message}`,
              sender: 'bot',
              isError: true
            }]
          }
        }
        return conv
      }))
    }
  }

  const deleteConversation = (id) => {
    const remaining = conversations.filter(c => c.id !== id)
    setConversations(remaining)
    if (currentConvId === id) {
      setCurrentConvId(remaining.length > 0 ? remaining[0].id : null)
    }
  }

  return {
    conversations,
    currentConversation,
    currentConvId,
    setCurrentConvId,
    createNewChat,
    sendMessage,
    deleteConversation
  }
}