export const generateSessionId = () => {
  return `session_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
}

export const sendMessageToApi = async (sessionId, message) => {
  try {
    const response = await fetch(`/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message }),
    })

    if (!response.ok) {
      const errorText = await response.text()
      throw new Error(`API error: ${response.status} - ${errorText}`)
    }

    // Handle JSON parsing safely
    const text = await response.text()
    let data
    try {
      data = JSON.parse(text)
    } catch (e) {
      throw new Error(`Invalid JSON response: ${text.substring(0, 50)}...`)
    }

    // Normalize the unpredictable backend response structure
    const botResponse = 
      typeof data === 'string' ? data :
      data.response || data.message || data.result || data.text || data.answer || 
      JSON.stringify(data)

    return {
      text: botResponse,
      sources: data.sources || []
    }

  } catch (error) {
    console.error('Chat API Error:', error)
    throw error
  }
}