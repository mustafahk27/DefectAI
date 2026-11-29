import { CameraView, useCameraPermissions } from 'expo-camera';
import { StatusBar } from 'expo-status-bar';
import { useRef, useState } from 'react';
import {
  ActivityIndicator,
  Dimensions,
  Image,
  Keyboard,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';

const { width: SCREEN_W } = Dimensions.get('window');
const PREVIEW = SCREEN_W - 32;

const CLASS_COLORS = {
  crazing:          '#FF3C3C',
  inclusion:        '#3CB4FF',
  patches:          '#3CFF3C',
  pitted_surface:   '#FFB43C',
  'rolled-in_scale':'#B43CFF',
  scratches:        '#FFFF3C',
};

const DEFAULT_SERVER = 'http://192.168.1.100:8000';

// ─── Bounding box overlay ────────────────────────────────────────────────────
function BoxOverlay({ detections, containerSize }) {
  if (!detections.length) return null;
  return (
    <View style={[StyleSheet.absoluteFill, { overflow: 'hidden' }]} pointerEvents="none">
      {detections.map((d, i) => {
        const { x1, y1, x2, y2 } = d.bbox;
        const color = CLASS_COLORS[d.class] ?? '#FFFFFF';
        const left   = x1 * containerSize;
        const top    = y1 * containerSize;
        const width  = (x2 - x1) * containerSize;
        const height = (y2 - y1) * containerSize;
        return (
          <View key={i} style={{ position: 'absolute', left, top, width, height,
                                  borderWidth: 2, borderColor: color }}>
            <View style={{ backgroundColor: color, paddingHorizontal: 4, paddingVertical: 1,
                           alignSelf: 'flex-start', maxWidth: width }}>
              <Text style={{ color: '#000', fontSize: 10, fontWeight: '700' }} numberOfLines={1}>
                {d.class} {(d.confidence * 100).toFixed(0)}%
              </Text>
            </View>
          </View>
        );
      })}
    </View>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────
export default function App() {
  const [permission, requestPermission] = useCameraPermissions();
  const [serverUrl, setServerUrl]       = useState(DEFAULT_SERVER);
  const [editingUrl, setEditingUrl]     = useState(false);
  const [screen, setScreen]             = useState('camera'); // 'camera' | 'result'
  const [photo, setPhoto]               = useState(null);
  const [detections, setDetections]     = useState([]);
  const [loading, setLoading]           = useState(false);
  const [error, setError]               = useState(null);
  const [conf, setConf]                 = useState(0.25);
  const cameraRef = useRef(null);

  // ── Capture & detect ────────────────────────────────────────────────────
  async function capture() {
    if (!cameraRef.current) return;
    setError(null);
    try {
      const pic = await cameraRef.current.takePictureAsync({ quality: 0.8, base64: false });
      setPhoto(pic);
      setScreen('result');
      await detect(pic.uri);
    } catch (e) {
      setError('Camera error: ' + e.message);
    }
  }

  async function detect(uri) {
    setLoading(true);
    setDetections([]);
    try {
      const form = new FormData();
      form.append('file', { uri, name: 'photo.jpg', type: 'image/jpeg' });

      const res = await fetch(`${serverUrl}/detect?conf=${conf}`, {
        method: 'POST',
        body: form,
      });

      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const data = await res.json();
      setDetections(data.detections ?? []);
    } catch (e) {
      setError('Detection failed: ' + e.message);
    } finally {
      setLoading(false);
    }
  }

  function retake() {
    setScreen('camera');
    setPhoto(null);
    setDetections([]);
    setError(null);
  }

  // ── Permission gate ──────────────────────────────────────────────────────
  if (!permission) return <View style={s.container} />;
  if (!permission.granted) {
    return (
      <View style={s.container}>
        <Text style={s.permText}>Camera access is needed to capture defect images.</Text>
        <TouchableOpacity style={s.btn} onPress={requestPermission}>
          <Text style={s.btnText}>Grant Permission</Text>
        </TouchableOpacity>
      </View>
    );
  }

  // ── Server URL bar ───────────────────────────────────────────────────────
  const urlBar = (
    <View style={s.urlBar}>
      <Text style={s.urlLabel}>Server</Text>
      {editingUrl ? (
        <TextInput
          style={s.urlInput}
          value={serverUrl}
          onChangeText={setServerUrl}
          onBlur={() => setEditingUrl(false)}
          onSubmitEditing={() => { setEditingUrl(false); Keyboard.dismiss(); }}
          autoCapitalize="none"
          keyboardType="url"
          returnKeyType="done"
          autoFocus
        />
      ) : (
        <TouchableOpacity onPress={() => setEditingUrl(true)} style={{ flex: 1 }}>
          <Text style={s.urlText} numberOfLines={1}>{serverUrl}</Text>
        </TouchableOpacity>
      )}
    </View>
  );

  // ── Camera screen ────────────────────────────────────────────────────────
  if (screen === 'camera') {
    return (
      <KeyboardAvoidingView style={s.container} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <StatusBar style="light" />
        {urlBar}
        <CameraView ref={cameraRef} style={s.camera} facing="back">
          <View style={s.camOverlay}>
            <Text style={s.camHint}>Aim at a steel surface</Text>
            <TouchableOpacity style={s.shutter} onPress={capture}>
              <View style={s.shutterInner} />
            </TouchableOpacity>
            <View style={s.confRow}>
              <Text style={s.confLabel}>Conf: {conf.toFixed(2)}</Text>
              <TouchableOpacity onPress={() => setConf(c => Math.max(0.05, +(c - 0.05).toFixed(2)))}
                                style={s.confBtn}><Text style={s.confBtnTxt}>−</Text></TouchableOpacity>
              <TouchableOpacity onPress={() => setConf(c => Math.min(0.95, +(c + 0.05).toFixed(2)))}
                                style={s.confBtn}><Text style={s.confBtnTxt}>+</Text></TouchableOpacity>
            </View>
          </View>
        </CameraView>
      </KeyboardAvoidingView>
    );
  }

  // ── Result screen ────────────────────────────────────────────────────────
  const counts = detections.reduce((acc, d) => {
    acc[d.class] = (acc[d.class] ?? 0) + 1; return acc;
  }, {});

  return (
    <View style={s.container}>
      <StatusBar style="light" />
      {urlBar}

      <ScrollView contentContainerStyle={{ alignItems: 'center', paddingBottom: 32 }}>
        {/* Image + boxes */}
        <View style={{ width: PREVIEW, height: PREVIEW, marginTop: 12,
                       borderRadius: 8, overflow: 'hidden', backgroundColor: '#1e293b' }}>
          {photo && (
            <Image source={{ uri: photo.uri }} style={{ width: PREVIEW, height: PREVIEW }}
                   resizeMode="contain" />
          )}
          {!loading && <BoxOverlay detections={detections} containerSize={PREVIEW} />}
          {loading && (
            <View style={[StyleSheet.absoluteFill, s.loadOverlay]}>
              <ActivityIndicator size="large" color="#3B82F6" />
              <Text style={s.loadText}>Detecting…</Text>
            </View>
          )}
        </View>

        {/* Results summary */}
        {!loading && (
          <View style={s.resultCard}>
            {error ? (
              <Text style={s.errorText}>{error}</Text>
            ) : detections.length === 0 ? (
              <Text style={s.noDefect}>No defects detected</Text>
            ) : (
              <>
                <Text style={s.resultTitle}>
                  {detections.length} defect{detections.length > 1 ? 's' : ''} detected
                </Text>
                {Object.entries(counts).map(([cls, cnt]) => {
                  const color = CLASS_COLORS[cls] ?? '#fff';
                  const avgConf = detections
                    .filter(d => d.class === cls)
                    .reduce((s, d) => s + d.confidence, 0) / cnt;
                  return (
                    <View key={cls} style={s.defectRow}>
                      <View style={[s.dot, { backgroundColor: color }]} />
                      <Text style={s.defectName}>{cls}</Text>
                      <Text style={s.defectMeta}>×{cnt}  {(avgConf * 100).toFixed(0)}%</Text>
                    </View>
                  );
                })}
              </>
            )}
          </View>
        )}

        {/* Buttons */}
        <View style={s.btnRow}>
          <TouchableOpacity style={[s.btn, { flex: 1 }]} onPress={retake}>
            <Text style={s.btnText}>Retake</Text>
          </TouchableOpacity>
          {error && (
            <TouchableOpacity style={[s.btn, s.btnSecondary, { flex: 1, marginLeft: 8 }]}
                              onPress={() => detect(photo.uri)}>
              <Text style={s.btnText}>Retry</Text>
            </TouchableOpacity>
          )}
        </View>
      </ScrollView>
    </View>
  );
}

// ─── Styles ──────────────────────────────────────────────────────────────────
const s = StyleSheet.create({
  container:    { flex: 1, backgroundColor: '#0f172a' },
  urlBar:       { flexDirection: 'row', alignItems: 'center', backgroundColor: '#1e293b',
                  paddingHorizontal: 12, paddingVertical: 8, paddingTop: Platform.OS === 'ios' ? 52 : 12 },
  urlLabel:     { color: '#94a3b8', fontSize: 12, marginRight: 8 },
  urlText:      { color: '#60a5fa', fontSize: 12, flex: 1 },
  urlInput:     { flex: 1, color: '#60a5fa', fontSize: 12, borderBottomWidth: 1,
                  borderBottomColor: '#60a5fa', paddingVertical: 2 },
  camera:       { flex: 1 },
  camOverlay:   { flex: 1, justifyContent: 'flex-end', alignItems: 'center', paddingBottom: 48 },
  camHint:      { color: 'rgba(255,255,255,0.7)', fontSize: 13, marginBottom: 24 },
  shutter:      { width: 72, height: 72, borderRadius: 36, borderWidth: 4,
                  borderColor: '#fff', justifyContent: 'center', alignItems: 'center', marginBottom: 20 },
  shutterInner: { width: 56, height: 56, borderRadius: 28, backgroundColor: '#fff' },
  confRow:      { flexDirection: 'row', alignItems: 'center', gap: 8 },
  confLabel:    { color: '#fff', fontSize: 13, minWidth: 70 },
  confBtn:      { backgroundColor: 'rgba(255,255,255,0.2)', borderRadius: 16,
                  width: 32, height: 32, justifyContent: 'center', alignItems: 'center' },
  confBtnTxt:   { color: '#fff', fontSize: 18, lineHeight: 22 },
  loadOverlay:  { justifyContent: 'center', alignItems: 'center', backgroundColor: 'rgba(0,0,0,0.6)' },
  loadText:     { color: '#fff', marginTop: 8, fontSize: 14 },
  resultCard:   { width: PREVIEW, backgroundColor: '#1e293b', borderRadius: 8,
                  padding: 16, marginTop: 12 },
  resultTitle:  { color: '#f1f5f9', fontSize: 16, fontWeight: '700', marginBottom: 10 },
  noDefect:     { color: '#94a3b8', fontSize: 15, textAlign: 'center' },
  errorText:    { color: '#f87171', fontSize: 13 },
  defectRow:    { flexDirection: 'row', alignItems: 'center', marginBottom: 6 },
  dot:          { width: 10, height: 10, borderRadius: 5, marginRight: 8 },
  defectName:   { color: '#e2e8f0', fontSize: 14, flex: 1 },
  defectMeta:   { color: '#94a3b8', fontSize: 13 },
  btnRow:       { flexDirection: 'row', marginTop: 16, width: PREVIEW },
  btn:          { backgroundColor: '#3B82F6', borderRadius: 8, paddingVertical: 14,
                  alignItems: 'center' },
  btnSecondary: { backgroundColor: '#475569' },
  btnText:      { color: '#fff', fontSize: 16, fontWeight: '600' },
  permText:     { color: '#94a3b8', textAlign: 'center', margin: 24, fontSize: 15 },
});
