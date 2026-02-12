import { useState } from 'react'
import Navbar from './components/Navbar'
import Sidebar from './components/Sidebar'
import ChatContainer from './components/ChatContainer'
import { useChat } from './hooks/useChat'
import './App.css'

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true)
  
  // Custom hook handles all complex logic
  const {
    conversations,
    currentConversation,
    currentConvId,
    setCurrentConvId,
    createNewChat,
    sendMessage,
    deleteConversation
  } = useChat()

  return (
    <div className="app d-flex flex-column vh-100">
      <Navbar 
        sidebarOpen={sidebarOpen} 
        onToggleSidebar={() => setSidebarOpen(!sidebarOpen)} 
      />
      
      <div className="app-container d-flex flex-grow-1 overflow-hidden">
        <Sidebar
          conversations={conversations}
          currentConversationId={currentConvId}
          onNewChat={createNewChat}
          onSelectConversation={setCurrentConvId}
          onDeleteConversation={deleteConversation}
          isOpen={sidebarOpen}
        />
        
        <ChatContainer
          conversation={currentConversation}
          onSendMessage={sendMessage}
        />
      </div>
    </div>
  )
}