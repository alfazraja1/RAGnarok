import React from 'react';
import {
  Box,
  Button,
  IconButton,
  List,
  ListItemButton,
  ListItemText,
  Tooltip,
  Typography,
} from '@mui/material';
import { Add, DeleteOutline, ChatBubbleOutline } from '@mui/icons-material';
import { useChatSessions } from '../contexts/ChatSessionsContext';

const ChatSessionsSidebar: React.FC = () => {
  const { sessions, currentId, current, selectSession, newChat, deleteChat, loading } = useChatSessions();
  const activeId = current ? current.id : currentId;

  return (
    <Box>
      <Button
        variant="outlined"
        startIcon={<Add />}
        onClick={newChat}
        disabled={loading}
        fullWidth
        sx={{ mb: 1.5 }}
      >
        New Chat
      </Button>

      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 0.5 }}>
        <ChatBubbleOutline fontSize="small" color="primary" />
        <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
          Chats
        </Typography>
      </Box>

      {sessions.length === 0 ? (
        <Typography variant="caption" sx={{ color: 'text.disabled', px: 1 }}>
          No chats yet.
        </Typography>
      ) : (
        <List dense disablePadding>
          {sessions.map((s) => (
            <ListItemButton
              key={s.id}
              selected={s.id === activeId}
              onClick={() => selectSession(s.id)}
              sx={{ borderRadius: 1, mb: 0.25, pr: 1 }}
            >
              <ListItemText
                primary={s.title || 'New Chat'}
                primaryTypographyProps={{ noWrap: true, variant: 'body2' }}
              />
              <Tooltip title="Delete chat">
                <span>
                  <IconButton
                    edge="end"
                    size="small"
                    disabled={loading}
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteChat(s.id);
                    }}
                  >
                    <DeleteOutline fontSize="small" />
                  </IconButton>
                </span>
              </Tooltip>
            </ListItemButton>
          ))}
        </List>
      )}
    </Box>
  );
};

export default ChatSessionsSidebar;
