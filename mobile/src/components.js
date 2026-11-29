import Ionicons from '@expo/vector-icons/Ionicons';
import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors } from './theme';

export function Button({ label, icon, onPress, variant = 'primary', large = false, style }) {
  const primary = variant === 'primary';
  const tint = primary ? '#FFFFFF' : colors.primary;
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [
        s.button,
        large && s.buttonLarge,
        primary ? s.primary : s.secondary,
        pressed && s.pressed,
        style,
      ]}
    >
      <Ionicons name={icon} size={large ? 26 : 20} color={tint} />
      <Text style={[s.label, large && s.labelLarge, { color: tint }]}>{label}</Text>
    </Pressable>
  );
}

export function ConfidenceControl({ value, onChange, disabled = false }) {
  const step = (delta) => {
    const next = Math.min(0.95, Math.max(0.05, Number((value + delta).toFixed(2))));
    if (next !== value) onChange(next);
  };
  const stepper = (icon, label, delta) => (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={label}
      disabled={disabled}
      onPress={() => step(delta)}
      style={({ pressed }) => [s.stepper, pressed && s.pressed, disabled && s.disabled]}
    >
      <Ionicons name={icon} size={20} color={colors.primary} />
    </Pressable>
  );
  return (
    <View style={[s.card, s.confidence]}>
      <View style={{ flex: 1 }}>
        <Text style={s.cardTitle}>Minimum confidence</Text>
        <Text style={s.cardHint}>Lower finds more, with more false alarms</Text>
      </View>
      {stepper('remove', 'Lower minimum confidence', -0.05)}
      <Text style={s.value}>{Math.round(value * 100)}%</Text>
      {stepper('add', 'Raise minimum confidence', 0.05)}
    </View>
  );
}

export const shared = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  content: { padding: 20, gap: 16 },
});

const s = StyleSheet.create({
  button:      { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8,
                 minHeight: 50, paddingHorizontal: 16, borderRadius: 12, borderWidth: 2 },
  buttonLarge: { minHeight: 68, borderRadius: 16, gap: 12 },
  primary:     { backgroundColor: colors.primary, borderColor: colors.primary },
  secondary:   { backgroundColor: colors.surface, borderColor: colors.primary },
  label:       { fontSize: 16, fontWeight: '600' },
  labelLarge:  { fontSize: 19 },
  pressed:     { opacity: 0.7 },
  disabled:    { opacity: 0.4 },
  card:        { backgroundColor: colors.surface, borderRadius: 12, padding: 14 },
  confidence:  { flexDirection: 'row', alignItems: 'center', gap: 10 },
  cardTitle:   { color: colors.ink, fontSize: 15, fontWeight: '600' },
  cardHint:    { color: colors.muted, fontSize: 12, marginTop: 2 },
  stepper:     { width: 40, height: 40, borderRadius: 20, backgroundColor: colors.primarySoft,
                 alignItems: 'center', justifyContent: 'center' },
  value:       { color: colors.ink, fontSize: 17, fontWeight: '700', minWidth: 46,
                 textAlign: 'center', fontVariant: ['tabular-nums'] },
});
