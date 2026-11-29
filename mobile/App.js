import * as ImagePicker from 'expo-image-picker';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, BackHandler } from 'react-native';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { checkServer, DEFAULT_SERVER, detectDefects, toUploadJpeg } from './src/api';
import CameraScreen from './src/screens/CameraScreen';
import HomeScreen from './src/screens/HomeScreen';
import ResultScreen from './src/screens/ResultScreen';

const IDLE = { loading: false, error: null, detections: [] };

export default function App() {
  const [screen, setScreen] = useState('home');
  const [server, setServer] = useState(DEFAULT_SERVER);
  const [confidence, setConfidence] = useState(0.25);
  const [status, setStatus] = useState({ state: 'checking' });
  const [source, setSource] = useState(null);
  const [photo, setPhoto] = useState(null);
  const [result, setResult] = useState(IDLE);
  // Replies from superseded requests are dropped by comparing these counters.
  const detectionId = useRef(0);
  const statusId = useRef(0);

  const refreshStatus = useCallback(async () => {
    const id = ++statusId.current;
    setStatus({ state: 'checking' });
    let next;
    try {
      const health = await checkServer(server);
      next = { state: 'online', model: health.model.match(/M\d/)?.[0] ?? health.model };
    } catch {
      next = { state: 'offline' };
    }
    if (id === statusId.current) setStatus(next);
  }, [server]);

  useEffect(() => {
    if (screen === 'home') refreshStatus();
  }, [screen, refreshStatus]);

  async function analyze(image, threshold) {
    const id = ++detectionId.current;
    setSource(image);
    setPhoto(image);
    setResult({ ...IDLE, loading: true });
    setScreen('result');
    try {
      const jpeg = await toUploadJpeg(image);
      if (id !== detectionId.current) return;
      setPhoto(jpeg);
      const data = await detectDefects(server, jpeg.uri, threshold);
      if (id === detectionId.current) setResult({ ...IDLE, detections: data.detections ?? [] });
    } catch (e) {
      if (id === detectionId.current) setResult({ ...IDLE, error: e.message });
    }
  }

  async function upload() {
    try {
      const picked = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 1 });
      if (!picked.canceled) analyze(picked.assets[0], confidence);
    } catch (e) {
      Alert.alert("Couldn't open your photos", e.message);
    }
  }

  const goHome = useCallback(() => {
    detectionId.current += 1;
    setScreen('home');
  }, []);

  useEffect(() => {
    const subscription = BackHandler.addEventListener('hardwareBackPress', () => {
      if (screen === 'home') return false;
      goHome();
      return true;
    });
    return () => subscription.remove();
  }, [screen, goHome]);

  const openCamera = () => {
    detectionId.current += 1;
    setScreen('camera');
  };

  return (
    <SafeAreaProvider>
      <StatusBar style="dark" />
      {screen === 'home' && (
        <HomeScreen
          status={status}
          onRetryStatus={refreshStatus}
          onCamera={openCamera}
          onUpload={upload}
          confidence={confidence}
          onConfidence={setConfidence}
          server={server}
          onServer={setServer}
        />
      )}
      {screen === 'camera' && (
        <CameraScreen
          onCapture={(picture) => analyze(picture, confidence)}
          onUpload={upload}
          onClose={goHome}
        />
      )}
      {screen === 'result' && (
        <ResultScreen
          photo={photo}
          result={result}
          confidence={confidence}
          onConfidence={(next) => {
            setConfidence(next);
            analyze(source, next);
          }}
          onRetry={() => analyze(source, confidence)}
          onCamera={openCamera}
          onUpload={upload}
          onBack={goHome}
        />
      )}
    </SafeAreaProvider>
  );
}
