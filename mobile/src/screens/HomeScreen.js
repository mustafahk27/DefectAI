import Ionicons from '@expo/vector-icons/Ionicons';
import { useState } from 'react';
import { Image, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { Button, ConfidenceControl, shared } from '../components';
import { colors, DEFECTS } from '../theme';

function ServerStatus({ status, onRetry }) {
  const view = {
    checking: { text: 'Checking server', color: colors.muted },
    online:   { text: `Server connected, model ${status.model}`, color: colors.success },
    offline:  { text: 'Server not reachable. Tap to retry', color: colors.danger },
  }[status.state];
  return (
    <Pressable accessibilityRole="button" onPress={onRetry} style={s.status}>
      <View style={[s.statusDot, { backgroundColor: view.color }]} />
      <Text style={[s.statusText, { color: view.color }]}>{view.text}</Text>
    </Pressable>
  );
}

function ServerAddress({ server, onChange }) {
  const [draft, setDraft] = useState(server);
  const save = () => {
    const next = draft.trim().replace(/\/+$/, '');
    if (next) onChange(next);
    setDraft(next || server);
  };
  return (
    <View style={s.card}>
      <Text style={s.cardTitle}>Server address</Text>
      <View style={s.inputRow}>
        <TextInput
          accessibilityLabel="Server address"
          style={s.input}
          value={draft}
          onChangeText={setDraft}
          onEndEditing={save}
          onSubmitEditing={save}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          returnKeyType="done"
        />
        <Ionicons name="create-outline" size={18} color={colors.muted} />
      </View>
    </View>
  );
}

export default function HomeScreen({
  status, onRetryStatus, onCamera, onUpload, confidence, onConfidence, server, onServer,
}) {
  return (
    <SafeAreaView style={shared.screen}>
      <ScrollView
        contentContainerStyle={shared.content}
        keyboardShouldPersistTaps="handled"
        automaticallyAdjustKeyboardInsets
      >
        <View>
          <Text style={s.title}>DefectAI</Text>
          <Text style={s.subtitle}>Find defects on steel surfaces</Text>
          <ServerStatus status={status} onRetry={onRetryStatus} />
        </View>

        <View style={s.actions}>
          <Button large label="Take photo" icon="camera" onPress={onCamera} />
          <Button large label="Upload image" icon="images" variant="secondary" onPress={onUpload} />
        </View>

        <View>
          <Text style={s.sectionTitle}>What it can detect</Text>
          <View style={s.grid}>
            {Object.entries(DEFECTS).map(([key, defect]) => (
              <View key={key} style={s.specimen}>
                <View style={[s.sample, { borderColor: defect.color }]}>
                  <Image source={defect.sample} style={s.sampleImage} />
                </View>
                <Text style={s.specimenName}>{defect.name}</Text>
              </View>
            ))}
          </View>
        </View>

        <ConfidenceControl value={confidence} onChange={onConfidence} />
        <ServerAddress key={server} server={server} onChange={onServer} />
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  title:        { color: colors.ink, fontSize: 36, fontWeight: '800', letterSpacing: -0.8 },
  subtitle:     { color: colors.muted, fontSize: 16, marginTop: 2 },
  status:       { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 10, paddingVertical: 4 },
  statusDot:    { width: 8, height: 8, borderRadius: 4 },
  statusText:   { fontSize: 13, fontWeight: '600' },
  actions:      { gap: 12 },
  sectionTitle: { color: colors.ink, fontSize: 17, fontWeight: '700', marginBottom: 12 },
  grid:         { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between', rowGap: 12 },
  specimen:     { width: '31%' },
  sample:       { aspectRatio: 1, borderRadius: 4, borderBottomWidth: 5, overflow: 'hidden' },
  sampleImage:  { position: 'absolute', width: '100%', height: '100%' },
  specimenName: { color: colors.ink, fontSize: 12, marginTop: 6 },
  card:         { backgroundColor: colors.surface, borderRadius: 12, padding: 14 },
  cardTitle:    { color: colors.ink, fontSize: 15, fontWeight: '600' },
  inputRow:     { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 8,
                  borderBottomWidth: 1, borderBottomColor: colors.line },
  input:        { flex: 1, color: colors.primary, fontSize: 15, paddingVertical: 8 },
});
