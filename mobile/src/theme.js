export const colors = {
  background: '#EEF1F3',
  surface: '#FFFFFF',
  ink: '#16212C',
  muted: '#546270',
  line: '#D5DCE2',
  primary: '#1D4E9E',
  primarySoft: '#E3EBF7',
  success: '#15803D',
  danger: '#B42318',
  camera: '#000000',
};

export const DEFECTS = {
  crazing:           { name: 'Crazing',         color: '#E5484D', onColor: '#FFFFFF', sample: require('../assets/samples/crazing.jpg') },
  inclusion:         { name: 'Inclusion',       color: '#0078D4', onColor: '#FFFFFF', sample: require('../assets/samples/inclusion.jpg') },
  patches:           { name: 'Patches',         color: '#218358', onColor: '#FFFFFF', sample: require('../assets/samples/patches.jpg') },
  pitted_surface:    { name: 'Pitted surface',  color: '#F76B15', onColor: '#16212C', sample: require('../assets/samples/pitted_surface.jpg') },
  'rolled-in_scale': { name: 'Rolled-in scale', color: '#8E4EC6', onColor: '#FFFFFF', sample: require('../assets/samples/rolled-in_scale.jpg') },
  scratches:         { name: 'Scratches',       color: '#FFC53D', onColor: '#16212C', sample: require('../assets/samples/scratches.jpg') },
};

export function defectInfo(key) {
  return DEFECTS[key] ?? { name: key, color: colors.muted, onColor: '#FFFFFF' };
}
