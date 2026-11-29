import Ionicons from '@expo/vector-icons/Ionicons';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { StatusBar } from 'expo-status-bar';
import { useRef, useState } from 'react';
import { ActivityIndicator, Linking, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, shared } from '../components';
import { colors } from '../theme';

function RoundButton({ icon, label, onPress }) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      onPress={onPress}
      style={({ pressed }) => [s.round, pressed && { opacity: 0.6 }]}
    >
      <Ionicons name={icon} size={26} color="#FFFFFF" />
    </Pressable>
  );
}

export default function CameraScreen({ onCapture, onUpload, onClose }) {
  const [permission, requestPermission] = useCameraPermissions();
  const [ready, setReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [error, setError] = useState(null);
  const camera = useRef(null);

  async function capture() {
    setCapturing(true);
    setError(null);
    try {
      onCapture(await camera.current.takePictureAsync({ quality: 0.9 }));
    } catch (e) {
      setError(`Couldn't take the photo. Try again. (${e.message})`);
      setCapturing(false);
    }
  }

  if (!permission) return <View style={s.container} />;

  if (!permission.granted) {
    const canAsk = permission.canAskAgain;
    return (
      <SafeAreaView style={shared.screen}>
        <View style={s.permission}>
          <Ionicons name="camera-outline" size={48} color={colors.primary} style={{ alignSelf: 'center' }} />
          <Text style={s.permissionText}>
            {canAsk
              ? 'Allow camera access to take photos of steel surfaces.'
              : 'Camera access is turned off. Turn it on in Settings to take photos.'}
          </Text>
          <Button
            label={canAsk ? 'Allow camera' : 'Open Settings'}
            icon={canAsk ? 'camera' : 'settings'}
            onPress={canAsk ? requestPermission : () => Linking.openSettings()}
          />
          <Button label="Upload image" icon="images" variant="secondary" onPress={onUpload} />
          <Button label="Back" icon="arrow-back" variant="secondary" onPress={onClose} />
        </View>
      </SafeAreaView>
    );
  }

  return (
    <View style={s.container}>
      <StatusBar style="light" />
      <CameraView
        ref={camera}
        style={StyleSheet.absoluteFill}
        facing="back"
        onCameraReady={() => setReady(true)}
      />
      <SafeAreaView style={s.overlay}>
        <View style={s.top}>
          <RoundButton icon="close" label="Close camera" onPress={onClose} />
          <Text style={s.hint}>Move close so the steel fills the screen</Text>
        </View>

        <View>
          {error && <Text style={s.error}>{error}</Text>}
          <View style={s.bottom}>
            <RoundButton icon="images" label="Upload image" onPress={onUpload} />
            <Pressable
              accessibilityRole="button"
              accessibilityLabel="Take photo"
              disabled={!ready || capturing}
              onPress={capture}
              style={({ pressed }) => [s.shutter, (pressed || !ready) && { opacity: 0.5 }]}
            >
              {capturing
                ? <ActivityIndicator color={colors.primary} />
                : <View style={s.shutterInner} />}
            </Pressable>
            <View style={s.spacer} />
          </View>
        </View>
      </SafeAreaView>
    </View>
  );
}

const s = StyleSheet.create({
  container:      { flex: 1, backgroundColor: colors.camera },
  overlay:        { flex: 1, justifyContent: 'space-between' },
  top:            { flexDirection: 'row', alignItems: 'center', gap: 12, padding: 16 },
  hint:           { flex: 1, color: '#FFFFFF', fontSize: 14, fontWeight: '600',
                    backgroundColor: 'rgba(0,0,0,0.55)', borderRadius: 8, padding: 10, overflow: 'hidden' },
  bottom:         { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-around',
                    paddingVertical: 24, backgroundColor: 'rgba(0,0,0,0.45)' },
  round:          { width: 52, height: 52, borderRadius: 26, backgroundColor: 'rgba(0,0,0,0.55)',
                    alignItems: 'center', justifyContent: 'center' },
  spacer:         { width: 52 },
  shutter:        { width: 78, height: 78, borderRadius: 39, borderWidth: 4, borderColor: '#FFFFFF',
                    alignItems: 'center', justifyContent: 'center' },
  shutterInner:   { width: 60, height: 60, borderRadius: 30, backgroundColor: '#FFFFFF' },
  error:          { color: '#FFFFFF', backgroundColor: colors.danger, padding: 12, textAlign: 'center' },
  permission:     { flex: 1, justifyContent: 'center', padding: 24, gap: 14 },
  permissionText: { color: colors.ink, fontSize: 16, textAlign: 'center', marginBottom: 8 },
});
