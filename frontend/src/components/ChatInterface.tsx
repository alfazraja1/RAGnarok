import React, { useState, useRef, useEffect } from 'react';
import {
  Box,
  TextField,
  IconButton,
  Typography,
  Paper,
  CircularProgress,
} from '@mui/material';
import { Send, AutoAwesome } from '@mui/icons-material';
import { sendQuery } from '../services/api';
import type { ChatMessage } from '../types';
import { generateId, useChatSessions } from '../contexts/ChatSessionsContext';
import ChatMessageComponent from './ChatMessage';

const ChatInterface: React.FC = () => {
  const { current, messages, sessionsLoaded, loading, setLoading, appendMessage } = useChatSessions();
  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async () => {
    const query = input.trim();
    if (!query || loading || !current) return;
    const sessionId = current.id;

    const userMsg: ChatMessage = {
      id: generateId(),
      role: 'user',
      content: query,
      timestamp: new Date(),
    };

    appendMessage(sessionId, userMsg);
    setInput('');
    setLoading(true);

    try {
      const response = await sendQuery(query);
      const assistantMsg: ChatMessage = {
        id: generateId(),
        role: 'assistant',
        content: response.data.answer,
        timestamp: new Date(),
        queryText: query,
        citations: response.data.citations,
        confidence: response.data.confidence,
        explanation: response.data.explanation,
        meta: response.meta,
      };
      appendMessage(sessionId, assistantMsg);
    } catch (err) {
      const errorMsg: ChatMessage = {
        id: generateId(),
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Failed to get response'}. Please ensure all services are running.`,
        timestamp: new Date(),
      };
      appendMessage(sessionId, errorMsg);
    } finally {
      setLoading(false);
    }
  };

  if (!sessionsLoaded) {
    return (
      <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', gap: 1.5 }}>
        <CircularProgress size={22} />
        <Typography variant="body2" sx={{ color: 'text.secondary' }}>
          Loading your chats...
        </Typography>
      </Box>
    );
  }

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* Messages */}
      <Box sx={{ flex: 1, overflow: 'auto', py: 2 }}>
        {messages.length === 0 && (
          <Box sx={{ textAlign: 'center', mt: 8 }}>
            <AutoAwesome sx={{ fontSize: 64, color: 'primary.main', mb: 2, opacity: 0.5 }} />
            <Typography variant="h5" sx={{ mb: 1, fontWeight: 600 }}>
              RAGnarok Knowledge Copilot
            </Typography>
            <Typography variant="body2" sx={{ color: 'text.secondary', maxWidth: 400, mx: 'auto' }}>
              Ask a question and get grounded, cited answers with confidence scores
              and full explainability.
            </Typography>
          </Box>
        )}
        {messages.map((msg) => (
          <ChatMessageComponent key={msg.id} message={msg} />
        ))}
        {loading && (
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, pl: 2 }}>
            <CircularProgress size={20} />
            <Typography variant="body2" sx={{ color: 'text.secondary' }}>
              Searching knowledge base...
            </Typography>
          </Box>
        )}
        <div ref={messagesEndRef} />
      </Box>

      {/* Input */}
      <Paper sx={{ p: 1.5, display: 'flex', gap: 1, alignItems: 'center' }}>
        <TextField
          fullWidth
          placeholder="Ask a question about your documents..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend(); } }}
          disabled={loading}
          size="small"
          multiline
          maxRows={3}
          sx={{ '& .MuiOutlinedInput-root': { borderRadius: 2 } }}
        />
        <IconButton
          color="primary"
          onClick={handleSend}
          disabled={!input.trim() || loading}
          sx={{
            bgcolor: 'primary.main',
            color: 'white',
            '&:hover': { bgcolor: 'primary.dark' },
            '&.Mui-disabled': { bgcolor: 'action.disabledBackground' },
          }}
        >
          <Send />
        </IconButton>
      </Paper>
    </Box>
  );
};

export default ChatInterface;
