// Settings for each image type.
const near = (s, c, d) => Math.abs(s - c) < d;
const TYPES = {
  chest: {
    key: 'chest', title: 'Chest X-ray', alt: 'Chest X-ray', n: 1024, size: 224, grid: 7, k: 1024, floor: .03, box: true, marks: true,
    files: ['model.onnx'], bytes: 14226584, mean: [127.5], std: [255 / 2048],
    names: ['Atelectasis', 'Consolidation', 'Infiltration', 'Pneumothorax', 'Edema', 'Emphysema', 'Fibrosis', 'Effusion', 'Pneumonia', 'Pleural thickening', 'Cardiomegaly', 'Nodule', 'Mass', 'Hernia', 'Lung lesion', 'Fracture', 'Lung opacity', 'Enlarged cardiomediastinum'],
    lab: 'Selected finding', area: "the radiologist's box", erase: 'Erase box area', cut: 'Scores are scaled so that 0.5 is the cut-off for each finding. They are not probabilities.',
    say: s => (near(s, .5, .03) ? 'Borderline' : s > .5 ? 'Positive' : 'Negative') + ' (cut-off 0.5)',
    credit: 'TorchXRayVision DenseNet121 scores, cut-off 0.5.',
    outs: ['s0', 's1', 's2', 's3', 'feat'],
    layers: [
      ['First convolution', '64 maps, 112 × 112. Mostly edges and contrast.'],
      ['Dense block 1', '256 maps, 56 × 56. Textures and outlines, such as ribs.'],
      ['Dense block 2', '512 maps, 28 × 28. Larger areas, less fine detail.'],
      ['Dense block 3', '1,024 maps, 14 × 14. Regions rather than edges.'],
      ['Dense block 4', '1,024 maps, 7 × 7. Used for the final scores.']],
    // box: x, y, width, height as fractions of the image (NIH annotations).
    samples: [
      { id: '00001369', f: 10, title: 'Cardiomegaly', note: 'Large heart', name: 'NIH 00001369', box: [0.3291, 0.2698, 0.5407, 0.3778], tip: 'Cover the heart, reset, then erase it. Compare the two scores.' },
      { id: '00009745', f: 10, title: 'Cardiomegaly', note: 'Has a pacemaker', name: 'NIH 00009745', box: [0.3217, 0.3905, 0.4455, 0.3735], tip: 'Erase the pacemaker but leave the heart.' },
      { id: '00001933', f: 8, title: 'Pneumonia', note: 'Left lower lung', name: 'NIH 00001933', box: [0.5418, 0.5651, 0.1714, 0.1894], tip: 'Erase the box area and check the pneumonia score.' },
      { id: '00013911', f: 11, title: 'Nodule', note: 'Right lung', name: 'NIH 00013911', box: [0.1153, 0.472, 0.0836, 0.0995], tip: 'Erase the nodule and check its score.' },
      { id: '00002578', f: 11, title: 'Nodule', note: 'Upper left lung', name: 'NIH 00002578', box: [0.7778, 0.3196, 0.0762, 0.0582], tip: 'Erase the nodule and see which other scores change.' },
      { id: '00022178', f: 8, title: 'Pneumonia', note: 'Right lower lung', name: 'NIH 00022178', box: [0.2275, 0.6444, 0.145, 0.1503], tip: 'Compare the marked box with the score and the heat map.' }]
  },
  skin: {
    key: 'skin', title: 'Skin', alt: 'Dermoscopic image', colour: true, n: 768, size: 224, grid: 7, k: 768, floor: .03, norm: true, marks: true, line: [255, 216, 77, 255],
    files: ['model-1.bin', 'model-2.bin', 'model-3.bin'], bytes: 52129605, mean: [123.675, 116.28, 103.53], std: [58.395, 57.12, 57.375],
    names: ['Malignant', 'Not malignant'],
    lab: 'Selected class', area: 'the outline', erase: 'Erase lesion', cut: 'Softmax scores, not a cancer risk.',
    say: (s, i) => 'Prediction: ' + ((i ? 1 - s : s) > .5 ? 'malignant' : 'not malignant') + (near(s, .5, .05) ? ' (borderline)' : ''),
    credit: 'ConvNeXt-Small scores, from 0 to 1.',
    outs: ['s0', 's1', 's2', 's3', 'feat'],
    layers: [
      ['Patch embedding', '96 maps, 56 × 56. Edges and colour changes.'],
      ['Stage 1', '96 maps, 56 × 56. Simple textures and borders.'],
      ['Stage 2', '192 maps, 28 × 28. Larger areas, less fine detail.'],
      ['Stage 3', '384 maps, 14 × 14. Regions rather than edges.'],
      ['Stage 4', '768 maps, 7 × 7. Used for the final scores.']],
    samples: [
      { id: 'ISIC_0035026', f: 0, title: 'Basal cell carcinoma', note: 'Large, blue-grey', name: 'HAM10000 ISIC_0035026', tip: 'Erase the lesion, then try the same on normal skin.' },
      { id: 'ISIC_0033560', f: 0, title: 'Melanoma', note: 'Two-toned', name: 'HAM10000 ISIC_0033560', tip: 'Open the heat map and blur only the brightest part.' },
      { id: 'ISIC_0028326', f: 0, title: 'Melanoma', note: 'Dark, uneven edge', name: 'HAM10000 ISIC_0028326', tip: 'Erase half of the lesion, then the rest.' },
      { id: 'ISIC_0025964', f: 0, title: 'Melanoma', note: 'Red dot beside it', name: 'HAM10000 ISIC_0025964', tip: 'Erase the lesion, then the small red dot next to it.' },
      { id: 'ISIC_0026437', f: 0, title: 'Mole (benign)', note: 'Large, unclear edge', name: 'HAM10000 ISIC_0026437', tip: 'Biopsy result: benign. Compare it with the prediction.' },
      { id: 'ISIC_0029441', f: 0, title: 'Mole (benign)', note: 'Blue dot inside', name: 'HAM10000 ISIC_0029441', tip: 'Erase the mole and check the score.' }]
  },
  eye: {
    key: 'eye', title: 'Eye', alt: 'Fundus photograph', colour: true, eye: true, n: 768, size: 512, grid: 16, k: 1280, floor: .01, marks: false, line: [255, 216, 77, 255],
    files: ['model.onnx'], bytes: 8046835, mean: [123.675, 116.28, 103.53], std: [58.395, 57.12, 57.375],
    names: ['Diabetic retinopathy grade'], grade: ['None', 'Mild', 'Moderate', 'Severe', 'Proliferative'],
    lab: 'Model output', area: 'the outline', erase: 'Erase lesions', cut: 'Regression output from 0 to 4, rounded to the nearest grade.',
    say: s => { const g = Math.min(4, Math.max(0, Math.round(s))); return `Predicted grade ${g}: ${['no retinopathy', 'mild', 'moderate', 'severe', 'proliferative'][g]}`; },
    credit: 'EfficientNet-B0 grade, from 0 to 4.',
    outs: ['s0', 's1', 's2', 's3', 'feat'],
    layers: [
      ['First convolution', '32 maps, 256 × 256. Edges and vessels.'],
      ['Block 2', '24 maps, 128 × 128. Vessel borders and small spots.'],
      ['Block 3', '40 maps, 64 × 64. Larger areas, fewer fine vessels.'],
      ['Block 5', '112 maps, 32 × 32. Regions rather than edges.'],
      ['Last convolution', '1,280 maps, 16 × 16. Used for the final grade.']],
    samples: [
      { id: 'IDRiD_65', f: 0, title: 'Bright deposits', note: 'Near the centre', name: 'IDRiD image 65', tip: 'Erase the lesions, then try a healthy area.' },
      { id: 'IDRiD_76', f: 0, title: 'Bright deposits', note: 'Left of the centre', name: 'IDRiD image 76', tip: 'Erase only the yellow deposits, then all the lesions.' },
      { id: 'IDRiD_80', f: 0, title: 'Few small spots', note: 'Hard to see', name: 'IDRiD image 80', tip: 'Show the outline. The lesions cover less than 1% of the image.' },
      { id: 'IDRiD_60', f: 0, title: 'Mixed lesions', note: 'One pale round spot', name: 'IDRiD image 60', tip: 'Erase the lesions, then the brightest area on the heat map.' },
      { id: 'IDRiD_56', f: 0, title: 'Mixed lesions', note: 'Towards the edges', name: 'IDRiD image 56', tip: 'Erase the lesions, reset, then cover them instead.' },
      { id: 'IDRiD_68', f: 0, title: 'Haemorrhages', note: 'Lower half', name: 'IDRiD image 68', tip: 'Erase the lesions and check the grade.' }]
  }
};
