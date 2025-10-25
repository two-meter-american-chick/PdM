import { useEffect, useState } from 'react'
import {
  Box,
  Button,
  CircularProgress,
  Container,
  Grid,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material'
import UploadFileIcon from '@mui/icons-material/UploadFile'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'
import axios from 'axios'

import './App.css'

type PredictionStatus = 'HEALTHY' | 'WARNING' | 'CRITICAL'

interface Prediction {
  timestamp: string
  rul: number
  status: PredictionStatus
  dataset?: string
}

interface PredictResponse {
  rul: number
  status: PredictionStatus
}

const statusColor: Record<PredictionStatus, string> = {
  HEALTHY: '#2e7d32',
  WARNING: '#ed6c02',
  CRITICAL: '#d32f2f',
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

function App() {
  const [csvContent, setCsvContent] = useState('')
  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState<PredictResponse | null>(null)
  const [history, setHistory] = useState<Prediction[]>([])
  const [trainStatus, setTrainStatus] = useState<string>('')
  const [trainJobId, setTrainJobId] = useState<string>('')
  const [trainLoading, setTrainLoading] = useState(false)

  const fetchHistory = async () => {
    try {
      const response = await axios.get<Prediction[]>(`${API_BASE_URL}/predict/history`)
      setHistory(response.data)
    } catch (error) {
      console.error('Failed to load history', error)
    }
  }

  useEffect(() => {
    fetchHistory()
  }, [])

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return
    const text = await file.text()
    setCsvContent(text)
  }

  const handlePredict = async () => {
    if (!csvContent) return
    setLoading(true)
    try {
      const response = await axios.post<PredictResponse>(`${API_BASE_URL}/predict`, {
        csv: { content: csvContent },
      })
      setPrediction(response.data)
      fetchHistory()
    } catch (error) {
      console.error('Prediction failed', error)
    } finally {
      setLoading(false)
    }
  }

  const startTraining = async () => {
    setTrainLoading(true)
    try {
      const response = await axios.post(`${API_BASE_URL}/train`, { dataset: 'FD001' })
      setTrainJobId(response.data.job_id)
      setTrainStatus(response.data.status)
    } catch (error) {
      console.error('Training start failed', error)
    } finally {
      setTrainLoading(false)
    }
  }

  return (
    <Container maxWidth="lg">
      <Typography variant="h4" component="h1" gutterBottom marginTop={4}>
        Прогноз Remaining Useful Life (RUL)
      </Typography>

      <Grid container spacing={4}>
        <Grid item xs={12} md={6}>
          <Paper elevation={3} sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              Загрузка данных (CSV)
            </Typography>
            <Button
              variant="outlined"
              component="label"
              startIcon={<UploadFileIcon />}
              sx={{ mb: 2 }}
            >
              Выбрать файл
              <input type="file" hidden accept=".csv,.txt" onChange={handleFileUpload} />
            </Button>

            <TextField
              label="CSV содержимое"
              multiline
              minRows={8}
              fullWidth
              value={csvContent}
              onChange={event => setCsvContent(event.target.value)}
              sx={{ mb: 2 }}
            />

            <Button
              variant="contained"
              startIcon={<PlayArrowIcon />}
              onClick={handlePredict}
              disabled={loading || !csvContent}
            >
              {loading ? <CircularProgress size={18} /> : 'Предсказать RUL'}
            </Button>
          </Paper>
        </Grid>

        <Grid item xs={12} md={6}>
          <Paper elevation={3} sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom>
              Результат
            </Typography>
            {prediction ? (
              <Box>
                <Typography variant="h5" sx={{ color: statusColor[prediction.status] }}>
                  Предсказанный RUL: {prediction.rul.toFixed(1)} циклов
                </Typography>
                <Typography variant="subtitle1">Статус: {prediction.status}</Typography>
              </Box>
            ) : (
              <Typography variant="body1" color="text.secondary">
                Результат появится после отправки данных
              </Typography>
            )}
          </Paper>
        </Grid>

        <Grid item xs={12}>
          <Paper elevation={3} sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              История запросов
            </Typography>
            <TableContainer>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Время</TableCell>
                    <TableCell>RUL</TableCell>
                    <TableCell>Статус</TableCell>
                    <TableCell>Датасет</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {history.map(entry => (
                    <TableRow key={entry.timestamp}>
                      <TableCell>{entry.timestamp}</TableCell>
                      <TableCell>{entry.rul.toFixed(1)}</TableCell>
                      <TableCell>
                        <Box component="span" sx={{ color: statusColor[entry.status] }}>
                          {entry.status}
                        </Box>
                      </TableCell>
                      <TableCell>{entry.dataset ?? '—'}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          </Paper>
        </Grid>

        <Grid item xs={12}>
          <Paper elevation={3} sx={{ p: 3 }}>
            <Typography variant="h6" gutterBottom>
              Управление обучением
            </Typography>
            <Box display="flex" alignItems="center" gap={2}>
              <Button variant="outlined" onClick={startTraining} disabled={trainLoading}>
                {trainLoading ? <CircularProgress size={18} /> : 'Запустить обучение'}
              </Button>
              {trainJobId && (
                <Typography variant="body1">Текущий job: {trainJobId} ({trainStatus})</Typography>
              )}
            </Box>
          </Paper>
        </Grid>
      </Grid>
    </Container>
  )
}

export default App
