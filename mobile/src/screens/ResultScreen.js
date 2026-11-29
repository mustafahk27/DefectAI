import Ionicons from '@expo/vector-icons/Ionicons';
import { useState } from 'react';
import {
  ActivityIndicator, Image, Pressable, ScrollView, StyleSheet, Text, useWindowDimensions, View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, ConfidenceControl, shared } from '../components';
import { colors, defectInfo } from '../theme';

function NumberTag({ number, defect }) {
  return (
    <View style={[s.tag, { backgroundColor: defect.color }]}>
      <Text style={[s.tagText, { color: defect.onColor }]}>{number}</Text>
    </View>
  );
}

function Boxes({ detections, width, height }) {
  return (
    <View style={[StyleSheet.absoluteFill, { pointerEvents: 'none' }]}>
      {detections.map((d, i) => {
        const { x1, y1, x2, y2 } = d.bbox;
        const defect = defectInfo(d.class);
        return (
          <View
            key={i}
            style={{
              position: 'absolute', left: x1 * width, top: y1 * height,
              width: (x2 - x1) * width, height: (y2 - y1) * height,
              borderWidth: 2, borderColor: defect.color,
            }}
          >
            <View style={s.boxTag}>
              <NumberTag number={i + 1} defect={defect} />
            </View>
          </View>
        );
      })}
    </View>
  );
}

export default function ResultScreen({
  photo, result, confidence, onConfidence, onRetry, onCamera, onUpload, onBack,
}) {
  const window = useWindowDimensions();
  const [showBoxes, setShowBoxes] = useState(true);
  const { loading, error, detections } = result;

  // Fit the whole photo, so the normalised boxes line up with what is shown.
  const aspect = photo.width / photo.height;
  const width = Math.min(window.width - 40, window.height * 0.55 * aspect);
  const height = width / aspect;
  const found = detections.length;

  return (
    <SafeAreaView style={shared.screen}>
      <View style={s.header}>
        <Pressable accessibilityRole="button" onPress={onBack} style={s.back}>
          <Ionicons name="chevron-back" size={22} color={colors.primary} />
          <Text style={s.link}>Home</Text>
        </Pressable>
        {found > 0 && (
          <Pressable accessibilityRole="button" onPress={() => setShowBoxes((v) => !v)} style={s.back}>
            <Ionicons name={showBoxes ? 'eye-off-outline' : 'eye-outline'} size={20} color={colors.primary} />
            <Text style={s.link}>{showBoxes ? 'Hide boxes' : 'Show boxes'}</Text>
          </Pressable>
        )}
      </View>

      <ScrollView contentContainerStyle={shared.content}>
        <View style={[s.frame, { width, height }]}>
          <Image source={{ uri: photo.uri }} style={{ width, height }} />
          {showBoxes && <Boxes detections={detections} width={width} height={height} />}
          {loading && (
            <View style={[StyleSheet.absoluteFill, s.loading]}>
              <ActivityIndicator size="large" color="#FFFFFF" />
              <Text style={s.loadingText}>Looking for defects</Text>
            </View>
          )}
        </View>

        {error && (
          <View style={[s.card, s.errorCard]}>
            <Text style={s.errorText}>{error}</Text>
            <Button label="Try again" icon="refresh" onPress={onRetry} />
          </View>
        )}

        {!loading && !error && (
          <View style={s.card}>
            <Text style={s.summary}>
              {found === 0 ? 'No defects found' : `${found} defect${found === 1 ? '' : 's'} found`}
            </Text>
            {found === 0 && (
              <Text style={s.advice}>Lower the minimum confidence, or take a closer, sharper photo.</Text>
            )}
            {detections.map((d, i) => {
              const defect = defectInfo(d.class);
              const percent = Math.round(d.confidence * 100);
              return (
                <View key={i} style={s.row}>
                  <NumberTag number={i + 1} defect={defect} />
                  <View style={{ flex: 1 }}>
                    <Text style={s.name}>{defect.name}</Text>
                    <View style={s.track}>
                      <View style={[s.fill, { width: `${percent}%`, backgroundColor: defect.color }]} />
                    </View>
                  </View>
                  <Text style={s.percent}>{percent}%</Text>
                </View>
              );
            })}
          </View>
        )}

        <ConfidenceControl value={confidence} onChange={onConfidence} disabled={loading} />

        <View style={s.actions}>
          <Button label="Take photo" icon="camera" onPress={onCamera} />
          <Button label="Upload image" icon="images" variant="secondary" onPress={onUpload} />
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  header:      { flexDirection: 'row', justifyContent: 'space-between', paddingHorizontal: 14 },
  back:        { flexDirection: 'row', alignItems: 'center', gap: 4, paddingVertical: 10, paddingHorizontal: 4 },
  link:        { color: colors.primary, fontSize: 16, fontWeight: '600' },
  frame:       { alignSelf: 'center', backgroundColor: colors.line, overflow: 'hidden' },
  loading:     { alignItems: 'center', justifyContent: 'center', gap: 10, backgroundColor: 'rgba(22,33,44,0.65)' },
  loadingText: { color: '#FFFFFF', fontSize: 15, fontWeight: '600' },
  card:        { backgroundColor: colors.surface, borderRadius: 12, padding: 16 },
  errorCard:   { gap: 14, borderLeftWidth: 5, borderLeftColor: colors.danger },
  errorText:   { color: colors.ink, fontSize: 15, lineHeight: 21 },
  summary:     { color: colors.ink, fontSize: 22, fontWeight: '800' },
  advice:      { color: colors.muted, fontSize: 14, marginTop: 6, lineHeight: 20 },
  row:         { flexDirection: 'row', alignItems: 'center', gap: 12, marginTop: 14 },
  name:        { color: colors.ink, fontSize: 15, fontWeight: '600' },
  track:       { height: 6, borderRadius: 3, backgroundColor: colors.background, marginTop: 6, overflow: 'hidden' },
  fill:        { height: 6 },
  percent:     { color: colors.ink, fontSize: 15, minWidth: 42, textAlign: 'right', fontVariant: ['tabular-nums'] },
  tag:         { minWidth: 20, height: 20, paddingHorizontal: 4, alignItems: 'center', justifyContent: 'center' },
  tagText:     { fontSize: 12, fontWeight: '800' },
  boxTag:      { position: 'absolute', left: -2, top: -2 },
  actions:     { gap: 12 },
});
