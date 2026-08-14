import React, { useState, useEffect, useCallback, useMemo } from 'react';
import {
  Box,
  Paper,
  Typography,
  Table,
  TableHead,
  TableBody,
  TableRow,
  TableCell,
  Chip,
  IconButton,
  Tooltip,
  Button,
  TextField,
  MenuItem,
  Select,
  FormControl,
  InputLabel,
  CircularProgress,
  Alert,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogContentText,
  DialogActions,
  TableContainer,
} from '@mui/material';
import {
  Description,
  PictureAsPdf,
  Article,
  Language,
  DeleteOutline,
  Autorenew,
  Warning,
  Refresh,
  CleaningServices,
  Download,
  Person,
} from '@mui/icons-material';
import {
  listDocuments,
  deleteDocument,
  reindexDocument,
  runRetentionSweep,
  viewDocument,
} from '../services/api';
import type { Document } from '../types';
import DocumentUpload from './DocumentUpload';

// Only these types can be ingested — the dashboard enforces the same
// restriction the backend does, and filters/labels documents by type.
const ALLOWED_UPLOAD_TYPES = ['pdf', 'docx', 'doc', 'txt'] as const;

const CLASSIFICATION_COLOR: Record<string, 'default' | 'success' | 'info' | 'warning' | 'error'> = {
  public: 'success',
  internal: 'info',
  confidential: 'warning',
  restricted: 'error',
};

const typeIcon = (type: string) => {
  if (type === 'pdf') return <PictureAsPdf color="error" fontSize="small" />;
  if (type === 'docx' || type === 'doc') return <Article color="primary" fontSize="small" />;
  if (type === 'url') return <Language color="secondary" fontSize="small" />;
  return <Description fontSize="small" />;
};

const formatSize = (bytes: number) => {
  if (!bytes) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

interface Props {
  onBack?: () => void;
}

const DocumentsDashboard: React.FC<Props> = ({ onBack }) => {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Document | null>(null);

  // Filters
  const [search, setSearch] = useState('');
  const [typeFilter, setTypeFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');
  const [uploaderFilter, setUploaderFilter] = useState('all');

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setDocuments(await listDocuments());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load documents');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const fileTypes = useMemo(
    () => Array.from(new Set(documents.map((d) => d.file_type).filter(Boolean))).sort(),
    [documents]
  );
  const uploaders = useMemo(
    () => Array.from(new Set(documents.map((d) => d.uploaded_by).filter(Boolean))).sort(),
    [documents]
  );

  const filtered = useMemo(
    () =>
      documents.filter((d) => {
        if (typeFilter !== 'all' && d.file_type !== typeFilter) return false;
        if (uploaderFilter !== 'all' && d.uploaded_by !== uploaderFilter) return false;
        if (statusFilter === 'expired' && !d.expired) return false;
        if (statusFilter !== 'all' && statusFilter !== 'expired' && d.status !== statusFilter) return false;
        if (search && !d.filename.toLowerCase().includes(search.toLowerCase())) return false;
        return true;
      }),
    [documents, typeFilter, uploaderFilter, statusFilter, search]
  );

  const stats = useMemo(() => {
    const total = documents.length;
    const chunks = documents.reduce((n, d) => n + (d.chunk_count || 0), 0);
    const expired = documents.filter((d) => d.expired).length;
    const size = documents.reduce((n, d) => n + (d.file_size || 0), 0);
    return { total, chunks, expired, size, uploaders: uploaders.length };
  }, [documents, uploaders]);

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

  const handleSweep = async () => {
    setBusyId('__sweep__');
    setError(null);
    setNotice(null);
    try {
      const res = await runRetentionSweep();
      setNotice(`Retention sweep: ${res.expired} expired, ${res.vectors_purged} vector set(s) purged`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retention sweep failed');
    } finally {
      setBusyId(null);
    }
  };

  const handleView = async (doc: Document) => {
    try {
      await viewDocument(doc.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open document');
    }
  };

  return (
    <Box sx={{ p: 3, overflow: 'auto' }}>
      {/* Header */}
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 2, flexWrap: 'wrap' }}>
        <Typography variant="h5" sx={{ fontWeight: 700, flex: 1 }}>
          Documents Dashboard
        </Typography>
        {onBack && (
          <Button size="small" variant="text" onClick={onBack}>
            Back to Chat
          </Button>
        )}
        <Button
          size="small"
          variant="outlined"
          startIcon={<CleaningServices />}
          onClick={handleSweep}
          disabled={!!busyId}
        >
          Retention Sweep
        </Button>
        <Button size="small" variant="outlined" startIcon={<Refresh />} onClick={load} disabled={loading}>
          Refresh
        </Button>
      </Box>

      {error && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>{error}</Alert>}
      {notice && <Alert severity="success" sx={{ mb: 2 }} onClose={() => setNotice(null)}>{notice}</Alert>}

      {/* Summary */}
      <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: 1.5, mb: 2 }}>
        {[
          { label: 'Documents', value: String(stats.total) },
          { label: 'Total Chunks', value: String(stats.chunks) },
          { label: 'Storage', value: formatSize(stats.size) },
          { label: 'Uploaders', value: String(stats.uploaders) },
          { label: 'Expired', value: String(stats.expired) },
        ].map(({ label, value }) => (
          <Paper key={label} sx={{ p: 1.5 }}>
            <Typography variant="caption" color="text.secondary">{label}</Typography>
            <Typography variant="h6" sx={{ fontWeight: 700 }}>{value}</Typography>
          </Paper>
        ))}
      </Box>

      {/* Upload (file + weblink) */}
      <Paper sx={{ p: 2, mb: 2 }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 700, mb: 0.5 }}>
          Add Documents
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ mb: 1.5, display: 'block' }}>
          Allowed file types: {ALLOWED_UPLOAD_TYPES.join(', ').toUpperCase()} — or ingest a webpage link.
        </Typography>
        <DocumentUpload onUploadComplete={load} />
      </Paper>

      {/* Filters */}
      <Paper sx={{ p: 2, mb: 2, display: 'flex', gap: 1.5, flexWrap: 'wrap', alignItems: 'center' }}>
        <TextField
          size="small"
          label="Search filename"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          sx={{ minWidth: 200, flex: 1 }}
        />
        <FormControl size="small" sx={{ minWidth: 140 }}>
          <InputLabel>File type</InputLabel>
          <Select value={typeFilter} label="File type" onChange={(e) => setTypeFilter(e.target.value)}>
            <MenuItem value="all">All types</MenuItem>
            {fileTypes.map((t) => (
              <MenuItem key={t} value={t}>{t.toUpperCase()}</MenuItem>
            ))}
          </Select>
        </FormControl>
        <FormControl size="small" sx={{ minWidth: 150 }}>
          <InputLabel>Uploaded by</InputLabel>
          <Select value={uploaderFilter} label="Uploaded by" onChange={(e) => setUploaderFilter(e.target.value)}>
            <MenuItem value="all">Anyone</MenuItem>
            {uploaders.map((u) => (
              <MenuItem key={u} value={u}>{u}</MenuItem>
            ))}
          </Select>
        </FormControl>
        <FormControl size="small" sx={{ minWidth: 140 }}>
          <InputLabel>Status</InputLabel>
          <Select value={statusFilter} label="Status" onChange={(e) => setStatusFilter(e.target.value)}>
            <MenuItem value="all">All</MenuItem>
            <MenuItem value="embedded">Embedded</MenuItem>
            <MenuItem value="chunked">Chunked</MenuItem>
            <MenuItem value="uploaded">Uploaded</MenuItem>
            <MenuItem value="expired">Expired</MenuItem>
          </Select>
        </FormControl>
        <Typography variant="body2" color="text.secondary">
          {filtered.length} of {documents.length}
        </Typography>
      </Paper>

      {/* Table */}
      <Paper>
        {loading && documents.length === 0 ? (
          <Box sx={{ display: 'flex', justifyContent: 'center', p: 4 }}><CircularProgress /></Box>
        ) : filtered.length === 0 ? (
          <Typography variant="body2" sx={{ p: 3, color: 'text.secondary', fontStyle: 'italic' }}>
            No documents match the current filters.
          </Typography>
        ) : (
          <TableContainer sx={{ overflowX: 'auto' }}>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell sx={{ fontWeight: 'bold' }}>Document</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Type</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Uploaded By</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Department</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Access</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Classification</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Size</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Chunks</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Ver</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }}>Status</TableCell>
                  <TableCell sx={{ fontWeight: 'bold' }} align="right">Actions</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {filtered.map((doc) => {
                  const busy = busyId === doc.id;
                  // Re-index needs the stored source file; link-ingested and
                  // file uploads both have one, but expired docs are read-only.
                  const canReindex = !doc.expired;
                  return (
                    <TableRow key={doc.id} hover>
                      <TableCell sx={{ maxWidth: 240 }}>
                        <Typography variant="body2" noWrap title={doc.filename}>{doc.filename}</Typography>
                      </TableCell>
                      <TableCell>
                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                          {typeIcon(doc.file_type)}
                          <Typography variant="caption">{(doc.file_type || '').toUpperCase()}</Typography>
                        </Box>
                      </TableCell>
                      <TableCell>
                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                          <Person fontSize="inherit" color="disabled" />
                          <Typography variant="body2">{doc.uploaded_by || 'unknown'}</Typography>
                        </Box>
                      </TableCell>
                      <TableCell><Typography variant="body2">{doc.department || '—'}</Typography></TableCell>
                      <TableCell><Chip label={doc.access_level || 'basic'} size="small" variant="outlined" /></TableCell>
                      <TableCell>
                        {doc.classification ? (
                          <Chip
                            label={doc.classification}
                            size="small"
                            variant="outlined"
                            color={CLASSIFICATION_COLOR[doc.classification] || 'default'}
                          />
                        ) : '—'}
                      </TableCell>
                      <TableCell>{formatSize(doc.file_size)}</TableCell>
                      <TableCell>{doc.chunk_count ?? 0}</TableCell>
                      <TableCell>v{doc.version ?? 1}</TableCell>
                      <TableCell>
                        <Chip
                          label={doc.expired ? 'expired' : doc.status}
                          size="small"
                          color={
                            doc.expired ? 'error'
                              : doc.status === 'embedded' ? 'success'
                              : doc.status === 'chunked' ? 'warning' : 'default'
                          }
                        />
                      </TableCell>
                      <TableCell align="right">
                        {busy ? (
                          <CircularProgress size={18} />
                        ) : (
                          <Box sx={{ display: 'flex', justifyContent: 'flex-end' }}>
                            <Tooltip title="View original">
                              <span>
                                <IconButton size="small" disabled={!!busyId} onClick={() => handleView(doc)}>
                                  <Download fontSize="small" />
                                </IconButton>
                              </span>
                            </Tooltip>
                            <Tooltip title={canReindex ? 'Re-index (re-chunk & re-embed)' : 'Expired documents cannot be re-indexed'}>
                              <span>
                                <IconButton
                                  size="small"
                                  disabled={!!busyId || !canReindex}
                                  onClick={() => handleReindex(doc)}
                                >
                                  <Autorenew fontSize="small" />
                                </IconButton>
                              </span>
                            </Tooltip>
                            <Tooltip title="Delete document">
                              <span>
                                <IconButton
                                  size="small"
                                  color="error"
                                  disabled={!!busyId}
                                  onClick={() => setDeleteTarget(doc)}
                                >
                                  <DeleteOutline fontSize="small" />
                                </IconButton>
                              </span>
                            </Tooltip>
                          </Box>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </TableContainer>
        )}
      </Paper>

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
          <Button color="error" variant="contained" onClick={handleDeleteConfirmed}>Delete</Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};

export default DocumentsDashboard;
