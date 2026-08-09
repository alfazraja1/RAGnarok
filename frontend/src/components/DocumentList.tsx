import React, { useState, useEffect, useCallback } from 'react';
import {
  Box,
  Typography,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Chip,
  CircularProgress,
  IconButton,
  Tooltip,
  Alert,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogContentText,
  DialogActions,
  Button,
} from '@mui/material';
import {
  Description,
  PictureAsPdf,
  Article,
  Language,
  DeleteOutline,
  Autorenew,
  Warning,
  CleaningServices,
} from '@mui/icons-material';
import { listDocuments, deleteDocument, reindexDocument, runRetentionSweep } from '../services/api';

const CLASSIFICATION_COLOR: Record<string, 'default' | 'success' | 'info' | 'warning' | 'error'> = {
  public: 'success',
  internal: 'info',
  confidential: 'warning',
  restricted: 'error',
};
import type { Document } from '../types';

interface Props {
  refreshTrigger?: number;
}

const DocumentList: React.FC<Props> = ({ refreshTrigger }) => {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Document | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const docs = await listDocuments();
      setDocuments(docs);
    } catch {
      // Silently fail on list
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, refreshTrigger]);

  const handleSweep = async () => {
    setBusyId('__sweep__');
    setError(null);
    setNotice(null);
    try {
      const res = await runRetentionSweep();
      setNotice(`Retention sweep: ${res.expired} document(s) expired, ${res.vectors_purged} vector set(s) purged`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retention sweep failed');
    } finally {
      setBusyId(null);
    }
  };

  const handleReindex = async (doc: Document) => {
    setBusyId(doc.id);
    setError(null);
    setNotice(null);
    try {
      const res = await reindexDocument(doc.id);
      setNotice(`Re-indexed ${doc.filename} — ${res.chunks_created} chunks, ${res.vectors_stored} vectors`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Re-index failed');
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteConfirmed = async () => {
    if (!deleteTarget) return;
    const doc = deleteTarget;
    setDeleteTarget(null);
    setBusyId(doc.id);
    setError(null);
    setNotice(null);
    try {
      await deleteDocument(doc.id);
      setNotice(`Deleted ${doc.filename}`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    } finally {
      setBusyId(null);
    }
  };

  const getIcon = (type: string) => {
    if (type === 'pdf') return <PictureAsPdf color="error" />;
    if (type === 'docx' || type === 'doc') return <Article color="primary" />;
    if (type === 'url') return <Language color="secondary" />;
    return <Description />;
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  if (loading && documents.length === 0) {
    return <CircularProgress size={20} />;
  }

  return (
    <Box>
      <Button
        size="small"
        variant="outlined"
        startIcon={<CleaningServices fontSize="small" />}
        onClick={handleSweep}
        disabled={!!busyId}
        fullWidth
        sx={{ mb: 1 }}
      >
        Run Retention Sweep
      </Button>

      {error && (
        <Alert severity="error" sx={{ mb: 1, fontSize: '0.75rem', py: 0 }} onClose={() => setError(null)}>
          {error}
        </Alert>
      )}
      {notice && (
        <Alert severity="success" sx={{ mb: 1, fontSize: '0.75rem', py: 0 }} onClose={() => setNotice(null)}>
          {notice}
        </Alert>
      )}

      {documents.length === 0 ? (
        <Typography variant="body2" sx={{ color: 'text.secondary', fontStyle: 'italic', py: 1 }}>
          No documents uploaded yet
        </Typography>
      ) : (
        <List dense>
          {documents.map((doc) => {
            const busy = busyId === doc.id;
            return (
              <ListItem
                key={doc.id}
                sx={{ px: 0, alignItems: 'flex-start' }}
                secondaryAction={
                  busy ? (
                    <CircularProgress size={16} sx={{ mr: 1 }} />
                  ) : (
                    <Box sx={{ display: 'flex' }}>
                      <Tooltip title="Re-index (re-chunk & re-embed)">
                        <span>
                          <IconButton edge="end" size="small" disabled={!!busyId} onClick={() => handleReindex(doc)}>
                            <Autorenew fontSize="small" />
                          </IconButton>
                        </span>
                      </Tooltip>
                      <Tooltip title="Delete document">
                        <span>
                          <IconButton edge="end" size="small" color="error" disabled={!!busyId} onClick={() => setDeleteTarget(doc)}>
                            <DeleteOutline fontSize="small" />
                          </IconButton>
                        </span>
                      </Tooltip>
                    </Box>
                  )
                }
              >
                <ListItemIcon sx={{ minWidth: 36, mt: 0.5 }}>{getIcon(doc.file_type)}</ListItemIcon>
                <ListItemText
                  sx={{ pr: 6 }}
                  primary={
                    <Typography variant="body2" noWrap>
                      {doc.filename}
                    </Typography>
                  }
                  secondary={
                    <Box sx={{ display: 'flex', gap: 0.5, mt: 0.5, flexWrap: 'wrap' }}>
                      <Chip label={formatSize(doc.file_size)} size="small" variant="outlined" />
                      <Chip label={`${doc.chunk_count} chunks`} size="small" variant="outlined" />
                      {doc.classification && (
                        <Chip
                          label={doc.classification}
                          size="small"
                          color={CLASSIFICATION_COLOR[doc.classification] || 'default'}
                          variant="outlined"
                        />
                      )}
                      {doc.version && doc.version > 1 && (
                        <Chip label={`v${doc.version}`} size="small" variant="outlined" />
                      )}
                      <Chip
                        label={doc.expired ? 'expired' : doc.status}
                        size="small"
                        color={doc.expired ? 'error' : doc.status === 'embedded' ? 'success' : doc.status === 'chunked' ? 'warning' : 'default'}
                      />
                    </Box>
                  }
                />
              </ListItem>
            );
          })}
        </List>
      )}

      <Dialog open={Boolean(deleteTarget)} onClose={() => setDeleteTarget(null)} maxWidth="xs" fullWidth>
        <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Warning color="warning" /> Delete document
        </DialogTitle>
        <DialogContent>
          <DialogContentText>
            Permanently delete <strong>{deleteTarget?.filename}</strong>? This removes the file, its
            chunks, and its vector embeddings. This cannot be undone.
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDeleteTarget(null)}>Cancel</Button>
          <Button color="error" variant="contained" onClick={handleDeleteConfirmed}>
            Delete
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default DocumentList;
