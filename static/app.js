/**
 * Unmute - High Performance Client Application Logic
 * Low-latency real-time video pipeline with binary WebSocket streaming,
 * in-flight flow control, interactive 3D hand skeleton visualizer, animated sign guide,
 * color-coded 5-finger anatomy, and responsive Practice Studio.
 */

// ================= HAND SKELETON CONNECTIONS REFERENCE =================
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],        // Thumb (indices 0..3)
  [0, 5], [5, 6], [6, 7], [7, 8],        // Index (indices 4..7)
  [5, 9], [9, 10], [10, 11], [11, 12],   // Middle (indices 8..11)
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring (indices 12..15)
  [13, 17], [17, 18], [18, 19], [19, 20],// Pinky (indices 16..19)
  [0, 17]                                // Palm base (index 20)
];

// ================= 5-FINGER UNIQUE COLOR PALETTE =================
const FINGER_COLORS = {
  thumb: "#ff9f1c",   // Neon Amber / Gold
  index: "#00f0ff",   // Electric Cyan
  middle: "#20bf6b",  // Emerald Green
  ring: "#9b5de5",    // Royal Purple
  pinky: "#f72585",   // Hot Pink / Magenta
  palm: "rgba(220, 235, 255, 0.65)" // Ice Silver
};

// 21-element joint color mapping
const JOINT_COLORS = [
  "#e2e8f0", // 0: Wrist
  FINGER_COLORS.thumb, FINGER_COLORS.thumb, FINGER_COLORS.thumb, FINGER_COLORS.thumb,       // 1-4: Thumb
  FINGER_COLORS.index, FINGER_COLORS.index, FINGER_COLORS.index, FINGER_COLORS.index,       // 5-8: Index
  FINGER_COLORS.middle, FINGER_COLORS.middle, FINGER_COLORS.middle, FINGER_COLORS.middle,   // 9-12: Middle
  FINGER_COLORS.ring, FINGER_COLORS.ring, FINGER_COLORS.ring, FINGER_COLORS.ring,           // 13-16: Ring
  FINGER_COLORS.pinky, FINGER_COLORS.pinky, FINGER_COLORS.pinky, FINGER_COLORS.pinky       // 17-20: Pinky
];

// Bone connection colors matching the 21 bones
const CONNECTION_COLORS = [
  // Thumb: [0, 1], [1, 2], [2, 3], [3, 4]
  FINGER_COLORS.thumb, FINGER_COLORS.thumb, FINGER_COLORS.thumb, FINGER_COLORS.thumb,
  // Index: [0, 5], [5, 6], [6, 7], [7, 8]
  FINGER_COLORS.palm, FINGER_COLORS.index, FINGER_COLORS.index, FINGER_COLORS.index,
  // Middle: [5, 9], [9, 10], [10, 11], [11, 12]
  FINGER_COLORS.palm, FINGER_COLORS.middle, FINGER_COLORS.middle, FINGER_COLORS.middle,
  // Ring: [9, 13], [13, 14], [14, 15], [15, 16]
  FINGER_COLORS.palm, FINGER_COLORS.ring, FINGER_COLORS.ring, FINGER_COLORS.ring,
  // Pinky: [13, 17], [17, 18], [18, 19], [19, 20]
  FINGER_COLORS.palm, FINGER_COLORS.pinky, FINGER_COLORS.pinky, FINGER_COLORS.pinky,
  // Palm base: [0, 17]
  FINGER_COLORS.palm
];

// ================= TOAST HELPER =================
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  const icon = type === "success" ? "✅" : (type === "error" ? "❌" : "ℹ️");
  toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    setTimeout(() => toast.remove(), 300);
  }, 3500);
}

// ================= INSTANT FALLBACK SIGN GUIDE MAP =================
// Comprehensive anatomical dictionary so Practice Studio and Inspector never show blank/generic text
const FALLBACK_SIGN_GUIDE = {
  "A": {
    sign: "A", category: "Alphabet",
    description: "Form a solid fist with all four fingers curled tightly. Rest the thumb straight upright along the outer side of the index finger.",
    tips: "Keep the thumb vertical along the index knuckle; do not fold it across the front fingers.",
    keypoints: [
      { finger: "Thumb", state: "Upright along index side" },
      { finger: "Index", state: "Curled tightly into fist" },
      { finger: "Middle", state: "Curled tightly into fist" },
      { finger: "Ring", state: "Curled tightly into fist" },
      { finger: "Pinky", state: "Curled tightly into fist" }
    ]
  },
  "B": {
    sign: "B", category: "Alphabet",
    description: "Hold all four fingers straight upright and glued together. Fold the thumb flat across the palm.",
    tips: "Keep upright fingers pressed together with zero gap, and tuck the thumb comfortably across your palm.",
    keypoints: [
      { finger: "Thumb", state: "Folded flat across palm" },
      { finger: "Index", state: "Straight upright (together)" },
      { finger: "Middle", state: "Straight upright (together)" },
      { finger: "Ring", state: "Straight upright (together)" },
      { finger: "Pinky", state: "Straight upright (together)" }
    ]
  },
  "C": {
    sign: "C", category: "Alphabet",
    description: "Curve all four fingers and thumb into an open, smooth 'C' arc like holding a cup.",
    tips: "Oppose the curved thumb to the arched fingers to form a clearly defined circular silhouette.",
    keypoints: [
      { finger: "Thumb", state: "Curved forward and upward" },
      { finger: "Index", state: "Curved downward in arc" },
      { finger: "Middle", state: "Curved downward in arc" },
      { finger: "Ring", state: "Curved downward in arc" },
      { finger: "Pinky", state: "Curved downward in arc" }
    ]
  },
  "D": {
    sign: "D", category: "Alphabet",
    description: "Extend index finger straight toward the ceiling. Curl middle, ring, and pinky down to touch the thumb tip, creating a circular loop.",
    tips: "Form an 'O' ring with middle, ring, pinky, and thumb, leaving the index finger pointing vertically.",
    keypoints: [
      { finger: "Thumb", state: "Touching middle & ring tips" },
      { finger: "Index", state: "Pointing straight upright" },
      { finger: "Middle", state: "Curled touching thumb" },
      { finger: "Ring", state: "Curled touching thumb" },
      { finger: "Pinky", state: "Curled touching thumb" }
    ]
  },
  "E": {
    sign: "E", category: "Alphabet",
    description: "Curl all four fingertips tightly downward so they rest along the top edge of the thumb tucked underneath.",
    tips: "Keep knuckles high with fingertips curled tightly downward against the thumb.",
    keypoints: [
      { finger: "Thumb", state: "Bent horizontally below tips" },
      { finger: "Index", state: "Curled down resting on thumb" },
      { finger: "Middle", state: "Curled down resting on thumb" },
      { finger: "Ring", state: "Curled down resting on thumb" },
      { finger: "Pinky", state: "Curled down resting on thumb" }
    ]
  },
  "F": {
    sign: "F", category: "Alphabet",
    description: "Touch the tips of thumb and index finger to form a round circle; extend middle, ring, and pinky straight up and fanned apart.",
    tips: "Similar to the universal 'OK' gesture; keep the remaining three fingers open and upright.",
    keypoints: [
      { finger: "Thumb", state: "Pinched touching index tip" },
      { finger: "Index", state: "Pinched touching thumb tip" },
      { finger: "Middle", state: "Straight upright fanned" },
      { finger: "Ring", state: "Straight upright fanned" },
      { finger: "Pinky", state: "Straight upright fanned" }
    ]
  },
  "G": {
    sign: "G", category: "Alphabet",
    description: "Extend index finger and thumb horizontally to the side parallel to each other like a small pinch caliper.",
    tips: "Point index finger horizontally with thumb parallel; curl middle, ring, and pinky into the palm.",
    keypoints: [
      { finger: "Thumb", state: "Extended parallel sideways" },
      { finger: "Index", state: "Extended parallel sideways" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "H": {
    sign: "H", category: "Alphabet",
    description: "Extend index and middle fingers straight horizontally side-by-side pointing sideways; thumb folded over ring.",
    tips: "Lock index and middle fingers tightly together pointing horizontally.",
    keypoints: [
      { finger: "Thumb", state: "Folded over ring finger" },
      { finger: "Index", state: "Extended horizontal sideways" },
      { finger: "Middle", state: "Extended horizontal sideways" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "I": {
    sign: "I", category: "Alphabet",
    description: "Extend pinky finger straight upright. Curl index, middle, and ring into a fist with thumb locked across.",
    tips: "Only the small pinky finger stands tall; keep all other fingers firmly closed.",
    keypoints: [
      { finger: "Thumb", state: "Folded across knuckles" },
      { finger: "Index", state: "Curled tightly into fist" },
      { finger: "Middle", state: "Curled tightly into fist" },
      { finger: "Ring", state: "Curled tightly into fist" },
      { finger: "Pinky", state: "Pointing straight upright" }
    ]
  },
  "J": {
    sign: "J", category: "Alphabet",
    description: "Hold the 'I' handshape (pinky up) and trace a curving 'J' swooping motion in the air with your wrist.",
    tips: "Start upright with the pinky and carve downward and inward in a smooth tracing motion.",
    keypoints: [
      { finger: "Thumb", state: "Folded across knuckles" },
      { finger: "Index", state: "Curled into fist" },
      { finger: "Middle", state: "Curled into fist" },
      { finger: "Ring", state: "Curled into fist" },
      { finger: "Pinky", state: "Upright tracing 'J' arc" }
    ]
  },
  "K": {
    sign: "K", category: "Alphabet",
    description: "Index finger points straight up, middle finger angles slightly forward, and thumb tip rests at the base of middle finger.",
    tips: "Place thumb tip between the base knuckles of index and middle fingers; middle finger tilts slightly forward.",
    keypoints: [
      { finger: "Thumb", state: "Placed between index & middle" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Angled slightly forward" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "L": {
    sign: "L", category: "Alphabet",
    description: "Extend thumb horizontally and index finger vertically to form a sharp 90-degree right angle 'L'.",
    tips: "Lock thumb fully horizontal and index finger vertical; curl remaining three fingers tightly into the palm.",
    keypoints: [
      { finger: "Thumb", state: "Extended 90° horizontal" },
      { finger: "Index", state: "Extended 90° vertical" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "M": {
    sign: "M", category: "Alphabet",
    description: "Tuck thumb underneath index, middle, and ring fingers, peeking out between ring and pinky fingers.",
    tips: "Think of the three humps of 'M'—drape index, middle, and ring fingers over the tucked thumb.",
    keypoints: [
      { finger: "Thumb", state: "Tucked under 3 fingers" },
      { finger: "Index", state: "Curled over thumb" },
      { finger: "Middle", state: "Curled over thumb" },
      { finger: "Ring", state: "Curled over thumb" },
      { finger: "Pinky", state: "Curled on side" }
    ]
  },
  "N": {
    sign: "N", category: "Alphabet",
    description: "Tuck thumb underneath index and middle fingers, peeking out between middle and ring fingers.",
    tips: "Think of the two humps of 'N'—drape index and middle fingers over the tucked thumb.",
    keypoints: [
      { finger: "Thumb", state: "Tucked under 2 fingers" },
      { finger: "Index", state: "Curled over thumb" },
      { finger: "Middle", state: "Curled over thumb" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "O": {
    sign: "O", category: "Alphabet",
    description: "Touch all four fingertips to the thumb tip to create a smooth circular 'O' shape.",
    tips: "Form a circular aperture with all fingertips touching the thumb tip, resembling looking through a lens.",
    keypoints: [
      { finger: "Thumb", state: "Curved touching all tips" },
      { finger: "Index", state: "Curved touching thumb tip" },
      { finger: "Middle", state: "Curved touching thumb tip" },
      { finger: "Ring", state: "Curved touching thumb tip" },
      { finger: "Pinky", state: "Curved touching thumb tip" }
    ]
  },
  "P": {
    sign: "P", category: "Alphabet",
    description: "Form the 'K' finger shape (thumb between index and middle) but tilt wrist downward so index points forward/down.",
    tips: "Hold the 'K' handshape and tilt the hand downward from the wrist.",
    keypoints: [
      { finger: "Thumb", state: "Placed between index & middle" },
      { finger: "Index", state: "Pointing forward/down" },
      { finger: "Middle", state: "Pointing downward" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "Q": {
    sign: "Q", category: "Alphabet",
    description: "Same caliper handshape as 'G' (index and thumb parallel) but tilted downward toward the floor.",
    tips: "Point index finger and thumb straight down like picking up a coin.",
    keypoints: [
      { finger: "Thumb", state: "Pointing downward parallel" },
      { finger: "Index", state: "Pointing downward parallel" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "R": {
    sign: "R", category: "Alphabet",
    description: "Extend index and middle fingers upright and cross middle finger tightly over the front of index finger.",
    tips: "Cross your fingers for good luck! Middle finger crosses over index; thumb folds across ring.",
    keypoints: [
      { finger: "Thumb", state: "Folded across ring finger" },
      { finger: "Index", state: "Extended upright crossed" },
      { finger: "Middle", state: "Crossed over index finger" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "S": {
    sign: "S", category: "Alphabet",
    description: "Clench all four fingers into a tight fist and wrap the thumb horizontally across the front knuckles.",
    tips: "Lock the thumb horizontally across the center of the fist, distinct from 'A' where thumb is alongside.",
    keypoints: [
      { finger: "Thumb", state: "Wrapped across front knuckles" },
      { finger: "Index", state: "Curled tightly into fist" },
      { finger: "Middle", state: "Curled tightly into fist" },
      { finger: "Ring", state: "Curled tightly into fist" },
      { finger: "Pinky", state: "Curled tightly into fist" }
    ]
  },
  "T": {
    sign: "T", category: "Alphabet",
    description: "Tuck thumb tip between index and middle fingers, with only the index finger curled over the thumb.",
    tips: "Only index finger drapes over thumb tip; middle, ring, and pinky remain in a fist.",
    keypoints: [
      { finger: "Thumb", state: "Tucked under index finger" },
      { finger: "Index", state: "Curled over thumb tip" },
      { finger: "Middle", state: "Curled tightly into fist" },
      { finger: "Ring", state: "Curled tightly into fist" },
      { finger: "Pinky", state: "Curled tightly into fist" }
    ]
  },
  "U": {
    sign: "U", category: "Alphabet",
    description: "Extend index and middle fingers straight upright, glued side-by-side with zero gap between them.",
    tips: "Keep index and middle fingers pressed tightly together; thumb folds across the ring finger.",
    keypoints: [
      { finger: "Thumb", state: "Folded across ring finger" },
      { finger: "Index", state: "Straight upright (glued together)" },
      { finger: "Middle", state: "Straight upright (glued together)" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "V": {
    sign: "V", category: "Alphabet",
    description: "Extend index and middle fingers straight upright and spread them apart in a clear 'V' shape.",
    tips: "Separate index and middle fingers like the classic peace sign; thumb folds over ring finger.",
    keypoints: [
      { finger: "Thumb", state: "Folded across ring finger" },
      { finger: "Index", state: "Straight upright (spread apart)" },
      { finger: "Middle", state: "Straight upright (spread apart)" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "W": {
    sign: "W", category: "Alphabet",
    description: "Extend index, middle, and ring fingers straight upright and spread evenly; thumb holds pinky tip down.",
    tips: "Spread the three middle fingers evenly to form the letter 'W'; keep thumb holding pinky down.",
    keypoints: [
      { finger: "Thumb", state: "Holding pinky tip down" },
      { finger: "Index", state: "Straight upright spread" },
      { finger: "Middle", state: "Straight upright spread" },
      { finger: "Ring", state: "Straight upright spread" },
      { finger: "Pinky", state: "Curled down under thumb" }
    ]
  },
  "X": {
    sign: "X", category: "Alphabet",
    description: "Form a fist and bend only the top joints of index finger into a distinct hooked claw.",
    tips: "Curl the index finger like a pirate's hook while keeping remaining fingers closed.",
    keypoints: [
      { finger: "Thumb", state: "Folded across ring finger" },
      { finger: "Index", state: "Bent into hooked claw" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "Y": {
    sign: "Y", category: "Alphabet",
    description: "Extend thumb and pinky finger outward as far as possible; curl index, middle, and ring into palm.",
    tips: "Like the 'hang loose' surfer gesture; keep thumb and pinky extended wide laterally.",
    keypoints: [
      { finger: "Thumb", state: "Extended wide laterally" },
      { finger: "Index", state: "Curled into palm" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Extended wide laterally" }
    ]
  },
  "Z": {
    sign: "Z", category: "Alphabet",
    description: "Extend index finger forward and trace a crisp zigzag 'Z' in the air with the fingertip.",
    tips: "Use your extended index finger like a stylus to draw a 'Z' directly in front of your chest.",
    keypoints: [
      { finger: "Thumb", state: "Holding middle & ring down" },
      { finger: "Index", state: "Pointing tracing 'Z' trajectory" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "I LOVE YOU": {
    sign: "I LOVE YOU", category: "Phrase",
    description: "Extend thumb, index, and pinky fingers simultaneously; keep middle and ring fingers curled into the palm.",
    tips: "Combines the letters 'I', 'L', and 'Y' into one iconic gesture.",
    keypoints: [
      { finger: "Thumb", state: "Extended laterally" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "PEACE": {
    sign: "PEACE", category: "Phrase",
    description: "Extend index and middle fingers straight upright in an open 'V' shape; curl ring and pinky under thumb.",
    tips: "Classic peace sign; keep index and middle separated and palm facing forward.",
    keypoints: [
      { finger: "Thumb", state: "Folded across ring finger" },
      { finger: "Index", state: "Straight upright (spread)" },
      { finger: "Middle", state: "Straight upright (spread)" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "OKAY": {
    sign: "OKAY", category: "Phrase",
    description: "Touch index fingertip and thumb tip together in an 'O' loop; extend middle, ring, and pinky straight up.",
    tips: "Keep the three upright fingers fanned out neatly with palm facing forward.",
    keypoints: [
      { finger: "Thumb", state: "Pinching index fingertip" },
      { finger: "Index", state: "Pinching thumb fingertip" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "THUMBS UP": {
    sign: "THUMBS UP", category: "Phrase",
    description: "Make a firm fist and point the thumb straight upward toward the sky.",
    tips: "Ensure knuckles face sideways and thumb points straight toward the ceiling.",
    keypoints: [
      { finger: "Thumb", state: "Pointing straight upward" },
      { finger: "Index", state: "Curled into tight fist" },
      { finger: "Middle", state: "Curled into tight fist" },
      { finger: "Ring", state: "Curled into tight fist" },
      { finger: "Pinky", state: "Curled into tight fist" }
    ]
  },
  "STOP": {
    sign: "STOP", category: "Phrase",
    description: "Hold all five fingers fully extended with open flat palm facing forward directly toward the camera.",
    tips: "Universal stop handshape; keep fingers comfortably spread with palm pushed forward.",
    keypoints: [
      { finger: "Thumb", state: "Extended outward" },
      { finger: "Index", state: "Extended straight upright" },
      { finger: "Middle", state: "Extended straight upright" },
      { finger: "Ring", state: "Extended straight upright" },
      { finger: "Pinky", state: "Extended straight upright" }
    ]
  },
  "HELLO": {
    sign: "HELLO", category: "Phrase",
    description: "Open flat hand positioned near the temple, then saluted slightly outward and forward.",
    tips: "Friendly wave / salute motion; open hand with fingers together moving outward.",
    keypoints: [
      { finger: "Thumb", state: "Extended alongside palm" },
      { finger: "Index", state: "Straight upright flat" },
      { finger: "Middle", state: "Straight upright flat" },
      { finger: "Ring", state: "Straight upright flat" },
      { finger: "Pinky", state: "Straight upright flat" }
    ]
  },
  "THANK YOU": {
    sign: "THANK YOU", category: "Phrase",
    description: "Flat hand starts with fingertips touching the chin/lips, then gently moves outward toward the other person.",
    tips: "Extend flat hand forward with palm facing slightly upward.",
    keypoints: [
      { finger: "Thumb", state: "Extended alongside palm" },
      { finger: "Index", state: "Straight upright flat" },
      { finger: "Middle", state: "Straight upright flat" },
      { finger: "Ring", state: "Straight upright flat" },
      { finger: "Pinky", state: "Straight upright flat" }
    ]
  },
  "YES": {
    sign: "YES", category: "Phrase",
    description: "Make an 'S' fist and nod it up and down from the wrist like a head nodding yes.",
    tips: "Hold a firm fist and tilt the wrist down and back up.",
    keypoints: [
      { finger: "Thumb", state: "Folded across knuckles" },
      { finger: "Index", state: "Curled into fist" },
      { finger: "Middle", state: "Curled into fist" },
      { finger: "Ring", state: "Curled into fist" },
      { finger: "Pinky", state: "Curled into fist" }
    ]
  },
  "NO": {
    sign: "NO", category: "Phrase",
    description: "Snap index and middle fingertips down onto the thumb tip like a closing bird's beak.",
    tips: "Quick closing tap of index + middle onto thumb tip.",
    keypoints: [
      { finger: "Thumb", state: "Tapping index & middle tips" },
      { finger: "Index", state: "Tapping thumb tip" },
      { finger: "Middle", state: "Tapping thumb tip" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "PLEASE": {
    sign: "PLEASE", category: "Phrase",
    description: "Flat open palm rubs in a gentle clockwise circle over the center of your chest.",
    tips: "Keep fingers together with palm flat facing the chest.",
    keypoints: [
      { finger: "Thumb", state: "Extended alongside palm" },
      { finger: "Index", state: "Straight upright flat" },
      { finger: "Middle", state: "Straight upright flat" },
      { finger: "Ring", state: "Straight upright flat" },
      { finger: "Pinky", state: "Straight upright flat" }
    ]
  },
  "0": {
    sign: "0", category: "Number",
    description: "Curved open oval with all fingertips touching the thumb tip, identical to letter 'O'.",
    tips: "Form an oval zero aperture with all finger pads touching thumb pad.",
    keypoints: [
      { finger: "Thumb", state: "Curved touching tips" },
      { finger: "Index", state: "Curved touching thumb" },
      { finger: "Middle", state: "Curved touching thumb" },
      { finger: "Ring", state: "Curved touching thumb" },
      { finger: "Pinky", state: "Curved touching thumb" }
    ]
  },
  "1": {
    sign: "1", category: "Number",
    description: "Index finger pointing straight up; thumb curls over remaining curled fingers.",
    tips: "Only index finger points up; palm faces forward.",
    keypoints: [
      { finger: "Thumb", state: "Holding curled fingers" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Curled into palm" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "2": {
    sign: "2", category: "Number",
    description: "Index and middle fingers extended straight upright in a 'V' shape; palm facing forward.",
    tips: "Identical to 'V' handshape; index and middle fingers spread.",
    keypoints: [
      { finger: "Thumb", state: "Holding ring & pinky" },
      { finger: "Index", state: "Straight upright (spread)" },
      { finger: "Middle", state: "Straight upright (spread)" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "3": {
    sign: "3", category: "Number",
    description: "Thumb, index, and middle fingers extended; ring and pinky curled into palm.",
    tips: "ASL 3 uses thumb, index, and middle, unlike the common European gesture.",
    keypoints: [
      { finger: "Thumb", state: "Extended outward" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Curled into palm" },
      { finger: "Pinky", state: "Curled into palm" }
    ]
  },
  "4": {
    sign: "4", category: "Number",
    description: "All four fingers extended straight upright and spread slightly; thumb folded flat across palm.",
    tips: "Thumb tucks firmly across the palm while four fingers stand tall.",
    keypoints: [
      { finger: "Thumb", state: "Folded flat across palm" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "5": {
    sign: "5", category: "Number",
    description: "All five fingers extended wide with open palm facing forward.",
    tips: "Identical to 'STOP' handshape with fingers spread comfortably.",
    keypoints: [
      { finger: "Thumb", state: "Extended outward" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "6": {
    sign: "6", category: "Number",
    description: "Thumb touches pinky fingertip; index, middle, and ring fingers extended straight up.",
    tips: "Remember: 6 touches pinky (smallest finger).",
    keypoints: [
      { finger: "Thumb", state: "Touching pinky fingertip" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Touching thumb fingertip" }
    ]
  },
  "7": {
    sign: "7", category: "Number",
    description: "Thumb touches ring fingertip; index, middle, and pinky fingers extended straight up.",
    tips: "Remember: 7 touches ring finger.",
    keypoints: [
      { finger: "Thumb", state: "Touching ring fingertip" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Touching thumb fingertip" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "8": {
    sign: "8", category: "Number",
    description: "Thumb touches middle fingertip; index, ring, and pinky fingers extended straight up.",
    tips: "Remember: 8 touches middle finger.",
    keypoints: [
      { finger: "Thumb", state: "Touching middle fingertip" },
      { finger: "Index", state: "Straight upright" },
      { finger: "Middle", state: "Touching thumb fingertip" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "9": {
    sign: "9", category: "Number",
    description: "Thumb touches index fingertip (pinched circle); middle, ring, and pinky fingers extended straight up.",
    tips: "Identical to letter 'F' and 'OKAY' handshape; 9 touches index finger.",
    keypoints: [
      { finger: "Thumb", state: "Touching index fingertip" },
      { finger: "Index", state: "Touching thumb fingertip" },
      { finger: "Middle", state: "Straight upright" },
      { finger: "Ring", state: "Straight upright" },
      { finger: "Pinky", state: "Straight upright" }
    ]
  },
  "THUMBS DOWN": {
    sign: "THUMBS DOWN", category: "Phrase",
    description: "Curl all four fingers loosely into a fist and point the thumb straight downward vertically.",
    tips: "Inverse of 'THUMBS UP'; thumb points cleanly downward away from curled fist.",
    keypoints: [
      { finger: "Thumb", state: "Extended straight downward" },
      { finger: "Index", state: "Curled into fist" },
      { finger: "Middle", state: "Curled into fist" },
      { finger: "Ring", state: "Curled into fist" },
      { finger: "Pinky", state: "Curled into fist" }
    ]
  }
};

// Dynamic & compound sign inspection metadata (kept separate from the 47-sign parity map)
const DYNAMIC_COMPOUND_GUIDES = {
  "HELP": {
    sign: "HELP",
    category: "Dynamic Phrase",
    fallbackCanonicalSign: "THUMBS UP",
    description: "Dynamic sign: place a thumbs-up fist onto your open non-dominant palm and lift both hands smoothly upward together.",
    tips: "Dynamic LSTM & dual-hand cue: keep the thumbs-up crisp while raising both palms toward chest height.",
    keypoints: [
      { finger: "Thumb", state: "Extended upright on closed fist" },
      { finger: "Index", state: "Curled into fist (lifted upward)" },
      { finger: "Middle", state: "Curled into fist (lifted upward)" },
      { finger: "Ring", state: "Curled into fist (lifted upward)" },
      { finger: "Pinky", state: "Curled into fist (lifted upward)" }
    ]
  },
  "WATER": {
    sign: "WATER",
    category: "Dynamic Phrase",
    fallbackCanonicalSign: "W",
    description: "Dynamic sign: form a 'W' handshape with index, middle, and ring fingers spread and tap the index side lightly against the chin twice.",
    tips: "Dynamic motion: maintain the 3-finger 'W' spread while pulsing twice near the chin.",
    keypoints: [
      { finger: "Thumb", state: "Clamping bent pinky inward" },
      { finger: "Index", state: "Straight upright (taps near chin)" },
      { finger: "Middle", state: "Straight upright spread apart" },
      { finger: "Ring", state: "Straight upright spread apart" },
      { finger: "Pinky", state: "Curled down beneath thumb" }
    ]
  },
  "NAMASTE": {
    sign: "NAMASTE",
    category: "Dynamic Greeting (ISL)",
    fallbackCanonicalSign: "B",
    description: "Bimanual greeting: press both flat open palms together in front of the chest with fingers pointing upward and bow slightly forward.",
    tips: "Bimanual ISL gesture: keep both flat palms aligned vertically in view of the camera.",
    keypoints: [
      { finger: "Thumb", state: "Resting along index edge" },
      { finger: "Index", state: "Flat upright (palms together)" },
      { finger: "Middle", state: "Flat upright (palms together)" },
      { finger: "Ring", state: "Flat upright (palms together)" },
      { finger: "Pinky", state: "Flat upright (palms together)" }
    ]
  },
  "WHAT": {
    sign: "WHAT",
    category: "Dynamic Question",
    fallbackCanonicalSign: "5",
    description: "Dynamic question sign: hold open flat palms facing upward at waist level and shake them gently side to side.",
    tips: "Dynamic motion: keep all five fingers relaxed and open while oscillating wrists laterally.",
    keypoints: [
      { finger: "Thumb", state: "Relaxed outward (palm up)" },
      { finger: "Index", state: "Open extended (lateral shake)" },
      { finger: "Middle", state: "Open extended (lateral shake)" },
      { finger: "Ring", state: "Open extended (lateral shake)" },
      { finger: "Pinky", state: "Open extended (lateral shake)" }
    ]
  }
};

// ================= 3D CANONICAL LANDMARK GENERATOR =================
// Produces full 3D coordinates [x, y, z] for canonical ASL handshapes
function getCanonicalLandmarks(sign) {
  const s = (sign || "A").toUpperCase().trim();
  
  // Base 3D coordinates (x: 0..1, y: 0..1, z: centered depth [-0.5..0.5])
  const wrist = [0.50, 0.84, 0.0];
  const mcps = [
    [0.40, 0.72, 0.02], // Thumb CMC (1)
    [0.42, 0.52, 0.0],  // Index MCP (5)
    [0.50, 0.50, 0.0],  // Middle MCP (9)
    [0.58, 0.52, 0.0],  // Ring MCP (13)
    [0.65, 0.56, 0.0]   // Pinky MCP (17)
  ];

  function buildFinger(mcpIdx, type, spreadDx = 0) {
    const mcp = mcps[mcpIdx];
    const mx = mcp[0], my = mcp[1], mz = mcp[2];

    if (type === "up") {
      const sx = spreadDx;
      return [
        [mx, my, mz],
        [mx + sx * 0.3, my - 0.12, mz - 0.01],
        [mx + sx * 0.7, my - 0.24, mz - 0.02],
        [mx + sx * 1.0, my - 0.36, mz - 0.03]
      ];
    } else if (type === "curl") {
      return [
        [mx, my, mz],
        [mx, my + 0.03, mz + 0.07],
        [mx, my + 0.08, mz + 0.13],
        [mx, my + 0.12, mz + 0.15]
      ];
    } else if (type === "hook") {
      return [
        [mx, my, mz],
        [mx, my - 0.10, mz + 0.03],
        [mx + 0.05, my - 0.06, mz + 0.10],
        [mx + 0.04, my + 0.02, mz + 0.12]
      ];
    } else if (type === "touch_thumb") {
      const targetPadX = 0.38 + (mcpIdx - 1) * 0.03;
      const targetPadY = 0.54 + (mcpIdx - 1) * 0.02;
      return [
        [mx, my, mz],
        [mx - 0.03, my - 0.05, mz + 0.04],
        [mx - 0.05, my - 0.02, mz + 0.07],
        [targetPadX, targetPadY, 0.09]
      ];
    } else if (type === "cross") {
      return [
        [mx, my, mz],
        [mx + 0.04, my - 0.12, mz + 0.04],
        [mx + 0.07, my - 0.24, mz + 0.06],
        [mx + 0.08, my - 0.36, mz + 0.07]
      ];
    } else if (type === "side") {
      return [
        [mx, my, mz],
        [mx - 0.10, my, mz],
        [mx - 0.20, my, mz],
        [mx - 0.28, my, mz]
      ];
    } else if (type === "down") {
      return [
        [mx, my, mz],
        [mx, my + 0.12, mz + 0.05],
        [mx, my + 0.24, mz + 0.08],
        [mx, my + 0.34, mz + 0.10]
      ];
    } else if (type === "curve") {
      return [
        [mx, my, mz],
        [mx - 0.04, my - 0.08, mz + 0.07],
        [mx - 0.08, my - 0.04, mz + 0.13],
        [mx - 0.10, my + 0.02, mz + 0.15]
      ];
    }
    return [[mx, my, mz], [mx, my - 0.1, mz], [mx, my - 0.2, mz], [mx, my - 0.3, mz]];
  }

  function buildThumb(type) {
    if (type === "side_up") { // A
      return [[0.40, 0.72, 0.02], [0.36, 0.62, 0.03], [0.35, 0.52, 0.04], [0.35, 0.42, 0.05]];
    } else if (type === "flat_across") { // B, E, 4
      return [[0.40, 0.72, 0.02], [0.46, 0.68, 0.06], [0.52, 0.66, 0.08], [0.56, 0.65, 0.09]];
    } else if (type === "extended_left") { // L, Y, ILY, STOP, 3
      return [[0.38, 0.72, 0.02], [0.28, 0.68, 0.03], [0.18, 0.65, 0.04], [0.08, 0.65, 0.04]];
    } else if (type === "thumbs_up") { // THUMBS UP
      return [[0.38, 0.70, 0.02], [0.34, 0.56, 0.03], [0.32, 0.42, 0.05], [0.30, 0.26, 0.06]];
    } else if (type === "thumbs_down") { // THUMBS DOWN, Q
      return [[0.38, 0.70, 0.02], [0.38, 0.80, 0.04], [0.38, 0.90, 0.06], [0.38, 0.98, 0.08]];
    } else if (type === "pinch_index") { // F, OKAY, 9
      return [[0.40, 0.72, 0.02], [0.38, 0.62, 0.05], [0.38, 0.54, 0.08], [0.38, 0.54, 0.09]];
    } else if (type === "curve_c") { // C
      return [[0.38, 0.72, 0.02], [0.30, 0.68, 0.06], [0.26, 0.60, 0.11], [0.28, 0.52, 0.14]];
    } else if (type === "curve_o") { // O, 0
      return [[0.38, 0.72, 0.02], [0.38, 0.62, 0.06], [0.42, 0.54, 0.10], [0.45, 0.50, 0.12]];
    } else if (type === "tuck_1") { // T
      return [[0.40, 0.72, 0.02], [0.44, 0.60, 0.05], [0.44, 0.50, 0.07], [0.45, 0.44, 0.09]];
    } else if (type === "tuck_2") { // N
      return [[0.40, 0.72, 0.02], [0.48, 0.60, 0.05], [0.52, 0.52, 0.07], [0.53, 0.46, 0.09]];
    } else if (type === "tuck_3") { // M
      return [[0.40, 0.72, 0.02], [0.52, 0.60, 0.05], [0.58, 0.54, 0.07], [0.60, 0.48, 0.09]];
    } else if (type === "across_knuckles") { // S, I, J
      return [[0.40, 0.72, 0.02], [0.46, 0.64, 0.08], [0.52, 0.62, 0.11], [0.56, 0.62, 0.12]];
    } else if (type === "between_k") { // K, P
      return [[0.40, 0.72, 0.02], [0.44, 0.60, 0.04], [0.46, 0.48, 0.06], [0.46, 0.38, 0.08]];
    } else if (type === "side_horiz") { // G
      return [[0.38, 0.70, 0.02], [0.30, 0.68, 0.03], [0.20, 0.66, 0.04], [0.12, 0.65, 0.04]];
    } else if (type === "touch_pinky") { // 6
      return [[0.40, 0.72, 0.02], [0.48, 0.65, 0.06], [0.56, 0.60, 0.09], [0.62, 0.58, 0.11]];
    } else if (type === "touch_ring") { // 7
      return [[0.40, 0.72, 0.02], [0.46, 0.62, 0.06], [0.52, 0.54, 0.09], [0.54, 0.50, 0.11]];
    } else if (type === "touch_middle") { // 8
      return [[0.40, 0.72, 0.02], [0.44, 0.60, 0.06], [0.48, 0.52, 0.09], [0.48, 0.48, 0.11]];
    }
    // Default folded
    return [[0.40, 0.72, 0.02], [0.44, 0.65, 0.06], [0.48, 0.62, 0.09], [0.50, 0.60, 0.10]];
  }

  let thumbT = "folded", idxT = "curl", midT = "curl", ringT = "curl", pnkT = "curl";
  let idxSpread = 0, midSpread = 0, ringSpread = 0, pnkSpread = 0;

  switch (s) {
    case "A": thumbT = "side_up"; break;
    case "B": thumbT = "flat_across"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.02; midSpread = 0.0; ringSpread = 0.02; pnkSpread = 0.04; break;
    case "C": thumbT = "curve_c"; idxT = midT = ringT = pnkT = "curve"; break;
    case "D": thumbT = "pinch_index"; idxT = "up"; midT = ringT = pnkT = "touch_thumb"; break;
    case "E": thumbT = "flat_across"; idxT = midT = ringT = pnkT = "curl"; break;
    case "F": thumbT = "pinch_index"; idxT = "touch_thumb"; midT = ringT = pnkT = "up"; midSpread = -0.04; ringSpread = 0.0; pnkSpread = 0.04; break;
    case "G": thumbT = "side_horiz"; idxT = "side"; break;
    case "H": thumbT = "folded"; idxT = "side"; midT = "side"; break;
    case "I": thumbT = "across_knuckles"; pnkT = "up"; break;
    case "J": thumbT = "across_knuckles"; pnkT = "up"; break;
    case "K": thumbT = "between_k"; idxT = "up"; midT = "up"; idxSpread = -0.05; midSpread = 0.03; break;
    case "L": thumbT = "extended_left"; idxT = "up"; break;
    case "M": thumbT = "tuck_3"; break;
    case "N": thumbT = "tuck_2"; break;
    case "O": thumbT = "curve_o"; idxT = midT = ringT = pnkT = "touch_thumb"; break;
    case "P": thumbT = "between_k"; idxT = "side"; midT = "down"; break;
    case "Q": thumbT = "thumbs_down"; idxT = "down"; break;
    case "R": thumbT = "folded"; idxT = "cross"; midT = "up"; break;
    case "S": thumbT = "across_knuckles"; break;
    case "T": thumbT = "tuck_1"; break;
    case "U": thumbT = "folded"; idxT = "up"; midT = "up"; idxSpread = -0.01; midSpread = 0.01; break;
    case "V": case "PEACE": thumbT = "folded"; idxT = "up"; midT = "up"; idxSpread = -0.08; midSpread = 0.08; break;
    case "W": thumbT = "folded"; idxT = "up"; midT = "up"; ringT = "up"; idxSpread = -0.08; midSpread = 0.0; ringSpread = 0.08; break;
    case "X": thumbT = "folded"; idxT = "hook"; break;
    case "Y": thumbT = "extended_left"; pnkT = "up"; pnkSpread = 0.12; break;
    case "Z": thumbT = "folded"; idxT = "up"; break;
    case "I LOVE YOU": thumbT = "extended_left"; idxT = "up"; pnkT = "up"; pnkSpread = 0.10; break;
    case "THUMBS UP": thumbT = "thumbs_up"; break;
    case "THUMBS DOWN": thumbT = "thumbs_down"; break;
    case "STOP": thumbT = "extended_left"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.02; midSpread = 0.0; ringSpread = 0.02; pnkSpread = 0.04; break;
    case "0": thumbT = "curve_o"; idxT = midT = ringT = pnkT = "touch_thumb"; break;
    case "1": thumbT = "folded"; idxT = "up"; break;
    case "2": thumbT = "folded"; idxT = "up"; midT = "up"; idxSpread = -0.06; midSpread = 0.06; break;
    case "3": thumbT = "extended_left"; idxT = "up"; midT = "up"; idxSpread = -0.04; midSpread = 0.04; break;
    case "4": thumbT = "flat_across"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.08; midSpread = -0.02; ringSpread = 0.04; pnkSpread = 0.10; break;
    case "5": thumbT = "extended_left"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.08; midSpread = -0.02; ringSpread = 0.04; pnkSpread = 0.10; break;
    case "6": thumbT = "touch_pinky"; idxT = midT = ringT = "up"; pnkT = "touch_thumb"; idxSpread = -0.04; midSpread = 0.0; ringSpread = 0.04; break;
    case "7": thumbT = "touch_ring"; idxT = midT = pnkT = "up"; ringT = "touch_thumb"; idxSpread = -0.04; midSpread = 0.0; pnkSpread = 0.06; break;
    case "8": thumbT = "touch_middle"; idxT = ringT = pnkT = "up"; midT = "touch_thumb"; idxSpread = -0.06; ringSpread = 0.02; pnkSpread = 0.06; break;
    case "9": case "OKAY": thumbT = "pinch_index"; idxT = "touch_thumb"; midT = ringT = pnkT = "up"; midSpread = -0.04; ringSpread = 0.0; pnkSpread = 0.05; break;
    case "HELLO":
      thumbT = "extended_left"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.06; midSpread = 0.0; ringSpread = 0.06; pnkSpread = 0.12; break;
    case "THANK YOU":
      thumbT = "flat_across"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.02; midSpread = 0.0; ringSpread = 0.02; pnkSpread = 0.04; break;
    case "YES":
      thumbT = "across_knuckles"; idxT = midT = ringT = pnkT = "curl"; break;
    case "NO":
      thumbT = "touch_middle"; idxT = midT = "touch_thumb"; ringT = pnkT = "curl"; break;
    case "PLEASE":
      thumbT = "flat_across"; idxT = midT = ringT = pnkT = "up"; idxSpread = -0.03; midSpread = 0.0; ringSpread = 0.03; pnkSpread = 0.06; break;
    default:
      thumbT = "side_up"; idxT = "up"; midT = "up"; ringT = "up"; pnkT = "up";
  }

  const lms = [wrist];
  lms.push(...buildThumb(thumbT));
  lms.push(...buildFinger(1, idxT, idxSpread));
  lms.push(...buildFinger(2, midT, midSpread));
  lms.push(...buildFinger(3, ringT, ringSpread));
  lms.push(...buildFinger(4, pnkT, pnkSpread));

  return lms;
}

// Neutral relaxed open hand pose for transition animations
function getNeutralHandLandmarks() {
  const wrist = [0.50, 0.84, 0.0];
  const thumb = [
    [0.40, 0.72, 0.02],
    [0.34, 0.65, 0.03],
    [0.28, 0.60, 0.04],
    [0.22, 0.56, 0.05]
  ];
  const index = [
    [0.42, 0.52, 0.0],
    [0.40, 0.40, 0.0],
    [0.38, 0.28, 0.0],
    [0.36, 0.16, 0.0]
  ];
  const middle = [
    [0.50, 0.50, 0.0],
    [0.50, 0.38, 0.0],
    [0.50, 0.26, 0.0],
    [0.50, 0.14, 0.0]
  ];
  const ring = [
    [0.58, 0.52, 0.0],
    [0.60, 0.40, 0.0],
    [0.62, 0.28, 0.0],
    [0.64, 0.16, 0.0]
  ];
  const pinky = [
    [0.65, 0.56, 0.0],
    [0.69, 0.45, 0.0],
    [0.72, 0.35, 0.0],
    [0.75, 0.24, 0.0]
  ];
  return [wrist, ...thumb, ...index, ...middle, ...ring, ...pinky];
}

// Linear interpolation between two 3D landmark sets
function interpolate3DLandmarks(lmsA, lmsB, t) {
  if (!lmsA || !lmsB) return lmsB || lmsA;
  const clampedT = Math.max(0, Math.min(1, t));
  return lmsA.map((ptA, i) => {
    const ptB = lmsB[i] || ptA;
    return [
      ptA[0] + (ptB[0] - ptA[0]) * clampedT,
      ptA[1] + (ptB[1] - ptA[1]) * clampedT,
      (ptA[2] || 0) + ((ptB[2] || 0) - (ptA[2] || 0)) * clampedT
    ];
  });
}

// ================= 3D PROCEDURAL & KEYFRAMED SIGN ANIMATIONS =================
// Generates accurate anatomical motion paths for dynamic ASL gestures
// (HELLO, THANK YOU, YES, NO, PLEASE, J, Z) and smooth organic transitions for static letters & numbers
function getSignKeyframedLandmarks(signName, t, neutralLms, targetLms) {
  const s = (signName || "A").toUpperCase().trim();
  const wrist = targetLms[0] || [0.50, 0.84, 0.0];
  const copyLms = (src) => src.map(pt => [pt[0], pt[1], pt[2] || 0]);

  // 1. HELLO: Side-to-side wrist-pivot waving oscillation (2 cycles)
  if (s === "HELLO") {
    const lms = copyLms(targetLms);
    const waveAngle = Math.sin(t * Math.PI * 4) * 0.22;
    const cosA = Math.cos(waveAngle);
    const sinA = Math.sin(waveAngle);
    const wx = wrist[0], wy = wrist[1];
    return lms.map((pt, i) => {
      if (i === 0) return pt;
      const dx = pt[0] - wx;
      const dy = pt[1] - wy;
      const flutter = Math.sin(t * Math.PI * 4 + i * 0.2) * 0.015;
      return [
        wx + dx * cosA - dy * sinA + flutter,
        wy + dx * sinA + dy * cosA,
        pt[2] + Math.sin(t * Math.PI * 4) * 0.03
      ];
    });
  }

  // 2. THANK YOU: Hand moves from chin/mouth outward and forward towards recipient
  if (s === "THANK YOU") {
    const lms = copyLms(targetLms);
    let forwardT = 0;
    if (t < 0.20) {
      forwardT = 0;
    } else if (t < 0.70) {
      forwardT = 0.5 - 0.5 * Math.cos(((t - 0.20) / 0.50) * Math.PI);
    } else {
      forwardT = 0.5 + 0.5 * Math.cos(((t - 0.70) / 0.30) * Math.PI);
    }
    const dy = -0.08 + forwardT * 0.16;
    const dz = -0.06 + forwardT * 0.22;
    return lms.map((pt, i) => {
      const tipBonus = (i % 4 === 0 && i > 0) ? forwardT * 0.05 : 0;
      return [
        pt[0],
        pt[1] + dy + tipBonus * 0.5,
        pt[2] + dz + tipBonus
      ];
    });
  }

  // 3. YES: Closed fist nodding up and down like a head nod (2 distinct nods)
  if (s === "YES") {
    const lms = copyLms(targetLms);
    const nodFactor = Math.sin(t * Math.PI * 4);
    const nodY = Math.max(0, nodFactor) * 0.07;
    const nodPitch = Math.max(0, nodFactor) * 0.12;
    const wy = wrist[1];
    return lms.map((pt, i) => {
      if (i === 0) return pt;
      const relY = pt[1] - wy;
      return [
        pt[0],
        pt[1] + nodY,
        pt[2] + relY * nodPitch
      ];
    });
  }

  // 4. NO: Index and Middle fingers double-snapping shut onto thumb pad
  if (s === "NO") {
    const lms = copyLms(targetLms);
    const snapT = Math.sin(t * Math.PI * 4);
    const openOffset = Math.max(0, snapT) * 0.08;
    return lms.map((pt, i) => {
      if ((i >= 6 && i <= 8) || (i >= 10 && i <= 12)) {
        return [pt[0], pt[1] - openOffset, pt[2] + openOffset * 0.5];
      }
      return pt;
    });
  }

  // 5. PLEASE: Flat open hand tracing circular motion on chest
  if (s === "PLEASE") {
    const lms = copyLms(targetLms);
    const radius = 0.045;
    const cx = Math.cos(t * Math.PI * 2) * radius;
    const cy = Math.sin(t * Math.PI * 2) * radius;
    return lms.map(pt => [pt[0] + cx, pt[1] + cy, pt[2]]);
  }

  // 6. 'J': Pinky finger traces J hook in the air
  if (s === "J") {
    const lms = copyLms(targetLms);
    let jX = 0, jY = 0;
    if (t < 0.40) {
      const u = t / 0.40;
      jY = u * 0.10;
    } else if (t < 0.75) {
      const u = (t - 0.40) / 0.35;
      const ang = u * Math.PI;
      jX = -Math.sin(ang) * 0.08;
      jY = 0.10 - (1 - Math.cos(ang)) * 0.04;
    } else {
      const u = (t - 0.75) / 0.25;
      jX = -0.08 * (1 - u);
      jY = 0.02 * (1 - u);
    }
    return lms.map((pt, i) => {
      if (i >= 18 && i <= 20) {
        return [pt[0] + jX, pt[1] + jY, pt[2]];
      }
      return [pt[0] + jX * 0.3, pt[1] + jY * 0.3, pt[2]];
    });
  }

  // 7. 'Z': Index fingertip traces 3-stroke Z in the air
  if (s === "Z") {
    const lms = copyLms(targetLms);
    let zX = 0, zY = 0;
    if (t < 0.30) {
      const u = t / 0.30;
      zX = -0.06 + u * 0.12;
      zY = -0.06;
    } else if (t < 0.65) {
      const u = (t - 0.30) / 0.35;
      zX = 0.06 - u * 0.12;
      zY = -0.06 + u * 0.12;
    } else if (t < 0.90) {
      const u = (t - 0.65) / 0.25;
      zX = -0.06 + u * 0.12;
      zY = 0.06;
    } else {
      const u = (t - 0.90) / 0.10;
      zX = 0.06 - u * 0.12;
      zY = 0.06 - u * 0.12;
    }
    return lms.map((pt, i) => {
      if (i >= 6 && i <= 8) {
        return [pt[0] + zX, pt[1] + zY, pt[2]];
      }
      return [pt[0] + zX * 0.25, pt[1] + zY * 0.25, pt[2]];
    });
  }

  // 8. Static Signs (A-Z, 0-9, I LOVE YOU, STOP, etc.):
  let blend = 0;
  if (t < 0.30) {
    const u = t / 0.30;
    blend = 0.5 - 0.5 * Math.cos(u * Math.PI);
  } else if (t < 0.75) {
    blend = 1.0;
  } else {
    const u = (t - 0.75) / 0.25;
    blend = 0.5 + 0.5 * Math.cos(u * Math.PI);
  }

  const baseLms = interpolate3DLandmarks(neutralLms, targetLms, blend);
  const breath = (blend > 0.8) ? Math.sin(t * Math.PI * 4) * 0.003 : 0;
  return baseLms.map(pt => [pt[0], pt[1] + breath, pt[2]]);
}

// ================= THREE.JS REAL 3D HAND VISUALIZER =================
// True WebGL volumetric 3D hand mesh with lit joints, bones, cybernetic palm plate, OrbitControls, and camera presets
class ThreeHandVisualizer {
  constructor(canvas, options = {}) {
    if (!canvas) return;
    this.canvas = canvas;
    this.options = Object.assign({
      width: canvas.width || 280,
      height: canvas.height || 280,
      canOrbit: true,
      canZoom: true,
      defaultView: 'front',
      enableDamping: true,
      showPalm: true,
      scale: 1.0,
      onPresetChanged: null
    }, options);

    this.activeSign = 'A';
    this.targetLms = null;
    this.neutralLms = (typeof getNeutralHandLandmarks === 'function') ? getNeutralHandLandmarks() : null;
    this.isAnimating = false;
    this.animStartTime = 0;
    this.reqId = null;

    this.presets = {
      front: { pos: { x: 0, y: 0.05, z: 2.7 }, target: { x: 0, y: 0.05, z: 0 } },
      side: { pos: { x: 2.5, y: 0.15, z: 0.6 }, target: { x: 0, y: 0.05, z: 0 } },
      top: { pos: { x: 0, y: 2.5, z: 0.4 }, target: { x: 0, y: 0.05, z: 0 } },
      isometric: { pos: { x: 1.5, y: 1.2, z: 1.9 }, target: { x: 0, y: 0.05, z: 0 } }
    };

    this.targetCamPos = null;
    this.targetCamTarget = null;
    this.isTransitioningCam = false;

    this.initThree();
  }

  initThree() {
    if (typeof THREE === 'undefined') {
      console.warn('THREE is not defined, WebGL 3D unavailable');
      return;
    }

    const w = this.options.width;
    const h = this.options.height;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 50);

    const initialPreset = this.presets[this.options.defaultView] || this.presets.front;
    this.camera.position.set(initialPreset.pos.x, initialPreset.pos.y, initialPreset.pos.z);

    try {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance'
      });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setSize(w, h, false);
      this.renderer.setClearColor(0x000000, 0);
    } catch (e) {
      console.error('Failed to create WebGLRenderer:', e);
      return;
    }

    // OrbitControls for silky smooth 360 degree drag orbit and mouse wheel zoom
    if (typeof THREE.OrbitControls !== 'undefined' && this.options.canOrbit) {
      this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = this.options.enableDamping;
      this.controls.dampingFactor = 0.08;
      this.controls.enableZoom = this.options.canZoom;
      this.controls.minDistance = 1.0;
      this.controls.maxDistance = 5.5;
      this.controls.target.set(initialPreset.target.x, initialPreset.target.y, initialPreset.target.z);

      this.controls.addEventListener('start', () => {
        this.isTransitioningCam = false;
        if (this.options.onPresetChanged) this.options.onPresetChanged(null);
      });
    }

    // Studio Lighting Rig for rich cybernetic depth
    const amb = new THREE.AmbientLight(0xffffff, 0.95);
    this.scene.add(amb);

    const keyLight = new THREE.DirectionalLight(0x00f0ff, 1.35);
    keyLight.position.set(2.5, 3.5, 2.5);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xf72585, 0.85);
    fillLight.position.set(-2.5, -1.5, 2.0);
    this.scene.add(fillLight);

    const topRim = new THREE.DirectionalLight(0xffffff, 0.65);
    topRim.position.set(0, 4.0, -2.5);
    this.scene.add(topRim);

    // Hand Hierarchy Group
    this.handGroup = new THREE.Group();
    this.scene.add(this.handGroup);

    this.buildHandMeshes();
    this.startLoop();
  }

  buildHandMeshes() {
    this.jointMeshes = [];
    this.boneMeshes = [];

    const F_COLORS = {
      wrist: 0xffffff,
      thumb: 0xff9f1c,
      index: 0x00f0ff,
      middle: 0x20bf6b,
      ring: 0x9b5de5,
      pinky: 0xf72585
    };

    const getLmColor = (i) => {
      if (i === 0) return F_COLORS.wrist;
      if (i >= 1 && i <= 4) return F_COLORS.thumb;
      if (i >= 5 && i <= 8) return F_COLORS.index;
      if (i >= 9 && i <= 12) return F_COLORS.middle;
      if (i >= 13 && i <= 16) return F_COLORS.ring;
      return F_COLORS.pinky;
    };

    // 21 Volumetric Joint Spheres
    const sphereGeo = new THREE.SphereGeometry(1, 16, 16);
    for (let i = 0; i < 21; i++) {
      const color = getLmColor(i);
      const isTip = [4, 8, 12, 16, 20].includes(i);
      const isWrist = i === 0;
      const radius = isWrist ? 0.068 : (isTip ? 0.056 : 0.046);

      const mat = new THREE.MeshStandardMaterial({
        color: color,
        roughness: 0.25,
        metalness: 0.60,
        emissive: color,
        emissiveIntensity: 0.35
      });
      const mesh = new THREE.Mesh(sphereGeo, mat);
      mesh.scale.set(radius, radius, radius);
      this.handGroup.add(mesh);
      this.jointMeshes.push(mesh);
    }

    // Volumetric Bone Cylinders
    this.connections = [
      { p1: 0, p2: 1, color: F_COLORS.thumb, r: 0.035 },
      { p1: 1, p2: 2, color: F_COLORS.thumb, r: 0.032 },
      { p1: 2, p2: 3, color: F_COLORS.thumb, r: 0.030 },
      { p1: 3, p2: 4, color: F_COLORS.thumb, r: 0.028 },

      { p1: 0, p2: 5, color: F_COLORS.wrist, r: 0.032 },
      { p1: 5, p2: 6, color: F_COLORS.index, r: 0.032 },
      { p1: 6, p2: 7, color: F_COLORS.index, r: 0.029 },
      { p1: 7, p2: 8, color: F_COLORS.index, r: 0.026 },

      { p1: 0, p2: 9, color: F_COLORS.wrist, r: 0.032 },
      { p1: 9, p2: 10, color: F_COLORS.middle, r: 0.032 },
      { p1: 10, p2: 11, color: F_COLORS.middle, r: 0.029 },
      { p1: 11, p2: 12, color: F_COLORS.middle, r: 0.026 },

      { p1: 0, p2: 13, color: F_COLORS.wrist, r: 0.032 },
      { p1: 13, p2: 14, color: F_COLORS.ring, r: 0.030 },
      { p1: 14, p2: 15, color: F_COLORS.ring, r: 0.028 },
      { p1: 15, p2: 16, color: F_COLORS.ring, r: 0.025 },

      { p1: 0, p2: 17, color: F_COLORS.wrist, r: 0.030 },
      { p1: 17, p2: 18, color: F_COLORS.pinky, r: 0.028 },
      { p1: 18, p2: 19, color: F_COLORS.pinky, r: 0.026 },
      { p1: 19, p2: 20, color: F_COLORS.pinky, r: 0.024 },

      { p1: 5, p2: 9, color: 0x94a3b8, r: 0.024 },
      { p1: 9, p2: 13, color: 0x94a3b8, r: 0.024 },
      { p1: 13, p2: 17, color: 0x94a3b8, r: 0.024 }
    ];

    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 12);
    for (const conn of this.connections) {
      const mat = new THREE.MeshStandardMaterial({
        color: conn.color,
        roughness: 0.35,
        metalness: 0.45
      });
      const mesh = new THREE.Mesh(cylGeo, mat);
      this.handGroup.add(mesh);
      this.boneMeshes.push({ mesh, conn });
    }

    // Translucent Cybernetic Palm Plate
    if (this.options.showPalm) {
      const palmGeo = new THREE.BufferGeometry();
      const positions = new Float32Array(4 * 3 * 3);
      palmGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const palmMat = new THREE.MeshStandardMaterial({
        color: 0x00f0ff,
        transparent: true,
        opacity: 0.22,
        roughness: 0.25,
        metalness: 0.15,
        side: THREE.DoubleSide
      });
      this.palmMesh = new THREE.Mesh(palmGeo, palmMat);
      this.handGroup.add(this.palmMesh);
    }
  }

  to3DCoords(lms) {
    if (!lms || lms.length < 21) return [];

    const wrist = lms[0];
    const middleMcp = lms[9] || [0.5, 0.5, 0];

    const cx = (wrist[0] + middleMcp[0]) / 2;
    const cy = (wrist[1] + middleMcp[1]) / 2;
    const cz = ((wrist[2] || 0) + (middleMcp[2] || 0)) / 2;

    const dx = middleMcp[0] - wrist[0];
    const dy = middleMcp[1] - wrist[1];
    const dz = (middleMcp[2] || 0) - (wrist[2] || 0);
    const palmLen = Math.sqrt(dx*dx + dy*dy + dz*dz) || 0.35;
    const scale = (0.75 / palmLen) * (this.options.scale || 1.0);

    return lms.map(pt => {
      const x = (pt[0] - cx) * scale;
      const y = -(pt[1] - cy) * scale + 0.1;
      const z = -((pt[2] !== undefined ? pt[2] : 0) - cz) * scale * 1.35;
      return new THREE.Vector3(x, y, z);
    });
  }

  updateMeshes(pts3D) {
    if (!pts3D || pts3D.length < 21) return;

    for (let i = 0; i < 21; i++) {
      if (this.jointMeshes[i]) {
        this.jointMeshes[i].position.copy(pts3D[i]);
      }
    }

    const up = new THREE.Vector3(0, 1, 0);
    for (let b = 0; b < this.boneMeshes.length; b++) {
      const { mesh, conn } = this.boneMeshes[b];
      const p1 = pts3D[conn.p1];
      const p2 = pts3D[conn.p2];
      if (!p1 || !p2) continue;

      mesh.position.copy(p1).add(p2).multiplyScalar(0.5);
      const dist = p1.distanceTo(p2);
      mesh.scale.set(conn.r, Math.max(0.01, dist), conn.r);

      const dir = new THREE.Vector3().subVectors(p2, p1).normalize();
      if (dir.lengthSq() > 0.0001) {
        mesh.quaternion.setFromUnitVectors(up, dir);
      }
    }

    if (this.palmMesh) {
      const posAttr = this.palmMesh.geometry.attributes.position;
      const tris = [
        [0, 1, 5],
        [0, 5, 9],
        [0, 9, 13],
        [0, 13, 17]
      ];
      let offset = 0;
      for (const [i1, i2, i3] of tris) {
        const v1 = pts3D[i1];
        const v2 = pts3D[i2];
        const v3 = pts3D[i3];
        posAttr.setXYZ(offset++, v1.x, v1.y, v1.z);
        posAttr.setXYZ(offset++, v2.x, v2.y, v2.z);
        posAttr.setXYZ(offset++, v3.x, v3.y, v3.z);
      }
      posAttr.needsUpdate = true;
      this.palmMesh.geometry.computeVertexNormals();
    }
  }

  setSign(signNameOrLms) {
    if (typeof signNameOrLms === 'string') {
      this.activeSign = signNameOrLms.toUpperCase();
      if (typeof getCanonicalLandmarks === 'function') {
        this.targetLms = getCanonicalLandmarks(this.activeSign);
      }
    } else if (Array.isArray(signNameOrLms)) {
      this.targetLms = signNameOrLms;
    }
    if (!this.isAnimating && this.targetLms) {
      const pts3D = this.to3DCoords(this.targetLms);
      this.updateMeshes(pts3D);
    }
    this.render();
  }

  setViewPreset(presetName) {
    const preset = this.presets[presetName];
    if (!preset) return;
    this.targetCamPos = new THREE.Vector3(preset.pos.x, preset.pos.y, preset.pos.z);
    this.targetCamTarget = new THREE.Vector3(preset.target.x, preset.target.y, preset.target.z);
    this.isTransitioningCam = true;
  }

  toggleAnimation() {
    this.isAnimating = !this.isAnimating;
    if (this.isAnimating) {
      this.animStartTime = performance.now();
    } else {
      if (this.targetLms) {
        const pts3D = this.to3DCoords(this.targetLms);
        this.updateMeshes(pts3D);
      }
      this.render();
    }
    return this.isAnimating;
  }

  startLoop() {
    if (this.reqId) return;
    const animate = (now) => {
      if (this.isPaused) {
        this.reqId = null;
        return;
      }
      this.reqId = requestAnimationFrame(animate);

      if (this.isTransitioningCam && this.targetCamPos) {
        this.camera.position.lerp(this.targetCamPos, 0.12);
        if (this.controls) {
          this.controls.target.lerp(this.targetCamTarget, 0.12);
        }
        if (this.camera.position.distanceTo(this.targetCamPos) < 0.02) {
          this.camera.position.copy(this.targetCamPos);
          if (this.controls) this.controls.target.copy(this.targetCamTarget);
          this.isTransitioningCam = false;
        }
      }

      if (this.controls) {
        this.controls.update();
      }

      if (this.isAnimating && this.targetLms && this.neutralLms) {
        const elapsed = (now - this.animStartTime) % 2200;
        const phase = elapsed / 2200;
        const lmsInterp = (typeof getSignKeyframedLandmarks === "function")
          ? getSignKeyframedLandmarks(this.activeSign, phase, this.neutralLms, this.targetLms)
          : interpolate3DLandmarks(this.neutralLms, this.targetLms, 0.5 - 0.5 * Math.cos(phase * Math.PI * 2));
        const pts3D = this.to3DCoords(lmsInterp);
        this.updateMeshes(pts3D);
      }

      this.render();
    };

    this.isPaused = false;
    this.reqId = requestAnimationFrame(animate);
  }

  pause() {
    this.isPaused = true;
    if (this.reqId) {
      cancelAnimationFrame(this.reqId);
      this.reqId = null;
    }
  }

  resume() {
    if (this.isPaused || !this.reqId) {
      this.isPaused = false;
      this.startLoop();
      this.render();
    }
  }

  render() {
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  dispose() {
    this.pause();
    if (this.controls) this.controls.dispose();
    if (this.renderer) this.renderer.dispose();
  }
}

// ================= 3D INTERACTIVE SKELETON RENDERER =================
// Renders canonical landmarks with true 3D perspective rotation, depth foreshortening, and unique 5-finger color coding
function renderReferenceSkeleton(canvas, signNameOrLms, options = {}) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  let lms;
  let signName = "";
  if (typeof signNameOrLms === "string") {
    signName = signNameOrLms;
    lms = getCanonicalLandmarks(signNameOrLms);
  } else if (Array.isArray(signNameOrLms)) {
    lms = signNameOrLms;
    signName = options.signName || "";
  }
  if (!lms || lms.length < 21) return;

  const scale = options.scale || 0.84;
  const cx = w / 2;
  const cy = h / 2 + (options.offsetY || 8);
  const yaw = options.yaw || 0.0;     // Y-axis rotation (radians)
  const pitch = options.pitch || 0.0; // X-axis rotation (radians)

  // Camera perspective parameters
  const camDist = 1.8;
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  // 3D rotation & perspective projection for each landmark
  const projPts = lms.map((pt, i) => {
    // Center point relative to palm center (0.50, 0.55, 0.0)
    const x0 = (pt[0] - 0.50);
    const y0 = (pt[1] - 0.55);
    const z0 = (pt[2] !== undefined ? pt[2] : 0.0);

    // 1. Rotate around Y axis (yaw)
    const x1 = x0 * cosY + z0 * sinY;
    const z1 = -x0 * sinY + z0 * cosY;
    const y1 = y0;

    // 2. Rotate around X axis (pitch)
    const y2 = y1 * cosP - z1 * sinP;
    const z2 = y1 * sinP + z1 * cosP;
    const x2 = x1;

    // 3. Perspective projection
    const fov = camDist / (camDist + z2);
    const px = cx + x2 * w * scale * fov;
    const py = cy + y2 * h * scale * fov;

    return {
      x: px,
      y: py,
      z: z2,
      fov: fov,
      idx: i
    };
  });

  // Base line thickness & glow
  const baseLineWidth = options.lineWidth || 3.5;
  const baseTipRadius = options.tipRadius || 6.5;
  const baseJointRadius = options.jointRadius || 3.8;

  // 1. Draw Glowing 3D Bone Connections with Finger-Specific Colors
  HAND_CONNECTIONS.forEach(([startIdx, endIdx], connIdx) => {
    const p1 = projPts[startIdx];
    const p2 = projPts[endIdx];
    if (!p1 || !p2) return;

    const avgFov = (p1.fov + p2.fov) / 2;
    const connColor = CONNECTION_COLORS[connIdx] || FINGER_COLORS.palm;

    ctx.save();
    ctx.lineWidth = Math.max(1.5, baseLineWidth * avgFov);
    ctx.strokeStyle = connColor;
    ctx.shadowColor = connColor;
    ctx.shadowBlur = (options.glowBlur !== undefined ? options.glowBlur : 10) * avgFov;
    ctx.lineCap = "round";

    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
    ctx.restore();
  });

  // 2. Draw 3D Landmark Joints & Glowing Fingertip Indicators
  // Sort joints back-to-front by depth (z) so closer joints draw on top
  const sortedIndices = projPts.map((p, idx) => idx).sort((a, b) => projPts[a].z - projPts[b].z);

  sortedIndices.forEach(idx => {
    const pt = projPts[idx];
    const isTip = [4, 8, 12, 16, 20].includes(idx);
    const jointColor = JOINT_COLORS[idx] || "#00f0ff";

    ctx.save();
    if (isTip) {
      // Fingertip Node: Outer glow aura with vibrant finger color + white core pip
      const r = Math.max(3, baseTipRadius * pt.fov);
      ctx.shadowColor = jointColor;
      ctx.shadowBlur = 12 * pt.fov;
      ctx.fillStyle = jointColor;

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, 2 * Math.PI);
      ctx.fill();

      // Inner white pip for crisp contrast
      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r * 0.45, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      // Inner Joint Node
      const r = Math.max(2, baseJointRadius * pt.fov);
      ctx.shadowBlur = 0;
      ctx.fillStyle = jointColor;

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, 2 * Math.PI);
      ctx.fill();

      // Subtle edge ring
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
      ctx.stroke();
    }
    ctx.restore();
  });

  // 3. Motion Indicator Trajectory for Dynamic Signs (J, Z, etc.)
  const upperSign = signName.toUpperCase().trim();
  if (["J", "Z", "HELLO", "THANK YOU", "YES", "NO", "PLEASE"].includes(upperSign)) {
    ctx.save();
    ctx.strokeStyle = "#ffe600";
    ctx.fillStyle = "#ffe600";
    ctx.lineWidth = 2.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    if (upperSign === "J") {
      ctx.arc(w * 0.72, h * 0.65, 20 * scale, 0, Math.PI * 0.8);
    } else if (upperSign === "Z") {
      ctx.moveTo(w * 0.35, h * 0.25);
      ctx.lineTo(w * 0.65, h * 0.25);
      ctx.lineTo(w * 0.35, h * 0.45);
      ctx.lineTo(w * 0.65, h * 0.45);
    } else {
      ctx.moveTo(w * 0.25, h * 0.22);
      ctx.lineTo(w * 0.75, h * 0.22);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }
}

class UnmuteApp {
  constructor() {
    this.activeTab = "camera-tab";
    this.isCameraRunning = false;
    this.ws = null;
    this.stream = null;
    
    // Performance & Flow Control
    this.isFrameInFlight = false;
    this.lastFrameSendTime = 0;
    this.minFrameIntervalMs = 30; // ~30 FPS network rate
    this.lastFrameTime = performance.now();
    this.frameCount = 0;
    this.fps = 0;

    // Active Render State
    this.latestLandmarks = null;
    this.secondaryLandmarks = null;
    this.fingerTrailHistory = [];
    this.lastDynamicPrediction = null;
    this.hasHands = false;

    // Practice Studio State
    this.practiceScoreVal = 0;
    this.currentPracticeItem = null;
    this.practiceHoldStart = 0;
    this.isPracticeSuccess = false;
    this.practiceCtx = null;

    // Sentence Composer & NLP Speech Alignment State
    this.languageMode = "ASL";
    this.liveSessionId = "live_camera_session";
    this.composedSentence = "";
    this.committedTokens = [];
    this.processedSentence = "";
    this.rawVideoTranscript = "";
    this.lastSpokenSentence = "";
    this.lastSpokenLanguage = "ASL";
    this.speechHistory = [];
    this.selectedVoiceURIs = {};
    this._sequenceReqCounter = 0;
    this.lastCommittedSign = "";
    this.lastCommittedTime = 0;
    this.activeConfidenceThreshold = 0.50; // default 50% for effortless recognition

    this.initDOMElements();
    this.setupEventListeners();
    this.initDictionary();
    this.initCustomGestures();
    this.startCamera();
  }

  initDOMElements() {
    this.tabButtons = document.querySelectorAll(".tab-btn");
    this.tabContents = document.querySelectorAll(".tab-content");

    // Camera Mode
    this.video = document.getElementById("webcam-video");
    this.canvas = document.getElementById("landmark-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.toggleSkeleton = document.getElementById("toggle-skeleton");
    this.toggleMirror = document.getElementById("toggle-mirror");
    this.btnCameraToggle = document.getElementById("btn-camera-toggle");
    this.camToggleIcon = document.getElementById("cam-toggle-icon");
    this.cameraPlaceholder = document.getElementById("camera-placeholder");
    this.btnStartCameraPrompt = document.getElementById("btn-start-camera-prompt");
    this.sensitivitySlider = document.getElementById("sensitivity-slider");
    this.sensitivityVal = document.getElementById("sensitivity-val");

    if (this.sensitivitySlider) {
      this.sensitivitySlider.value = 50;
      if (this.sensitivityVal) this.sensitivityVal.textContent = "50%";
    }

    // Telemetry & Sentence
    this.hudFps = document.querySelector("#hud-fps .val");
    this.hudLatency = document.querySelector("#hud-latency .val");
    this.hudHand = document.querySelector("#hud-hand .val");
    this.badgeSign = document.getElementById("badge-sign");
    this.badgeConf = document.getElementById("badge-conf");
    this.badgeConfFill = document.getElementById("badge-conf-fill");
    this.badgeType = document.getElementById("badge-type");
    this.floatingBadge = document.getElementById("floating-sign-badge");
    this.liveSubtitleOverlay = document.getElementById("live-subtitle-overlay");
    this.liveSubtitleText = document.getElementById("live-subtitle-text");
    this.processedSentenceRow = document.getElementById("processed-sentence-row");
    this.processedSentenceText = document.getElementById("processed-sentence-text");
    this.composedTextEl = document.getElementById("composed-text");
    this.tokenStreamChips = document.getElementById("token-stream-chips");
    this.activeLetterBadge = document.getElementById("active-letter-badge");
    this.activeLetterConf = document.getElementById("active-letter-conf");
    this.confidenceList = document.getElementById("confidence-list");

    // Actions & Dual-Language Speech Controls
    this.btnLangAsl = document.getElementById("btn-lang-asl");
    this.btnLangIsl = document.getElementById("btn-lang-isl");
    this.voiceLocaleBadge = document.getElementById("voice-locale-badge");
    this.voiceSelect = document.getElementById("voice-select");
    this.btnTts = document.getElementById("btn-tts");
    this.btnReplay = document.getElementById("btn-replay");
    this.btnCopy = document.getElementById("btn-copy");
    this.btnClear = document.getElementById("btn-clear");
    this.btnAddSpace = document.getElementById("btn-add-space");
    this.btnBackspace = document.getElementById("btn-backspace");
    this.btnPeriod = document.getElementById("btn-period");

    // Video Mode
    this.uploadDropzone = document.getElementById("upload-dropzone");
    this.videoFileInput = document.getElementById("video-file-input");
    this.btnBrowseVideo = document.getElementById("btn-browse-video");
    this.processingPanel = document.getElementById("processing-panel");
    this.videoProcBar = document.getElementById("video-proc-bar");
    this.videoProcPct = document.getElementById("video-proc-pct");
    this.procStatusMsg = document.getElementById("proc-status-msg");
    this.videoPreviewWrapper = document.getElementById("video-preview-wrapper");
    this.uploadedVideoPlayer = document.getElementById("uploaded-video-player");
    this.overlaySubText = document.getElementById("overlay-sub-text");
    this.videoPlayerActions = document.getElementById("video-player-actions");
    this.btnUploadAnother = document.getElementById("btn-upload-another");
    this.btnReplayVideo = document.getElementById("btn-replay-video");
    this.btnSpeakVideoTranscript = document.getElementById("btn-speak-video-transcript");
    this.videoFullTranscript = document.getElementById("video-full-transcript");
    this.videoRawGlosses = document.getElementById("video-raw-glosses");
    this.segmentsList = document.getElementById("segments-list");
    this.btnExportSrt = document.getElementById("btn-export-srt");
    this.btnExportVtt = document.getElementById("btn-export-vtt");
    this.btnExportJson = document.getElementById("btn-export-json");

    // Practice Studio
    this.practiceTargetLetter = document.getElementById("practice-target-letter");
    this.practiceTargetName = document.getElementById("practice-target-name");
    this.practiceTargetDesc = document.getElementById("practice-target-desc");
    this.practiceMatchPct = document.getElementById("practice-match-pct");
    this.practiceMatchBar = document.getElementById("practice-match-bar");
    this.practiceScore = document.getElementById("practice-score");
    this.btnSkipChallenge = document.getElementById("btn-skip-challenge");
    this.btnNextChallenge = document.getElementById("btn-next-challenge");
    this.practiceTargetCanvas = document.getElementById("practice-target-canvas");
    this.practiceVideo = document.getElementById("practice-video");
    this.practiceCanvas = document.getElementById("practice-canvas");
    if (this.practiceCanvas) {
      this.practiceCtx = this.practiceCanvas.getContext("2d");
    }
    this.practiceFeedbackBanner = document.getElementById("practice-feedback-banner");

    // Modal Inspector & 3D Interactive Visualizer
    this.inspectorModal = document.getElementById("sign-inspector-modal");
    this.modalCloseBtn = document.getElementById("modal-close-btn");
    this.modalSignTitle = document.getElementById("modal-sign-title");
    this.modalSignCategory = document.getElementById("modal-sign-category");
    this.modalSignCanvas = document.getElementById("modal-sign-canvas");
    this.modalSignDesc = document.getElementById("modal-sign-desc");
    this.modalSignTips = document.getElementById("modal-sign-tips");
    this.btnModalPractice = document.getElementById("btn-modal-practice");
    this.btnViewPracticeGuide = document.getElementById("btn-view-practice-guide");
    this.btnModalAnimToggle = document.getElementById("btn-modal-anim-toggle");
    this.modalViewPresetBtns = document.querySelectorAll(".view-preset-btn[data-view]");
    this.modalCanvasWrapper = document.querySelector(".canvas-3d-wrapper");
    this.modalKeypointsList = document.getElementById("modal-keypoints-list");
    this.activeInspectedSign = null;

    // Header Quick 3D Guide Button
    this.btnHeader3DGuide = document.getElementById("btn-header-3d-guide");

    // 3D Three.js WebGL Visualizer Instances
    this.modalVisualizer3D = null;
    this.practiceVisualizer3D = null;
    this.cameraRefVisualizer3D = null;

    // Modal 3D Perspective & Animated Guide State
    this.modalYaw = 0.0;
    this.modalPitch = 0.0;
    this.isModalDragging = false;
    this.modalDragLastX = 0;
    this.modalDragLastY = 0;
    this.modalAnimActive = false;
    this.modalAnimStartTime = 0;
    this.modalAnimReqId = null;

    // Practice Studio In-Card 3D State
    this.practiceYaw = 0.50;
    this.practicePitch = 0.28;
    this.isPracticeDragging = false;
    this.practiceDragLastX = 0;
    this.practiceDragLastY = 0;
    this.practiceAnimActive = false;
    this.practiceAnimStartTime = 0;
    this.practiceAnimReqId = null;
    this.btnPracticeAnimToggle = document.getElementById("btn-practice-anim-toggle");
    this.practiceViewPresetBtns = document.querySelectorAll(".view-preset-btn[data-pview]");
    this.practiceCanvasWrapper = document.getElementById("practice-canvas-wrapper");

    // Live Camera Tab 3D Reference State
    this.cameraRefCanvas = document.getElementById("camera-ref-canvas");
    this.cameraRefCanvasWrap = document.getElementById("camera-ref-canvas-wrap");
    this.cameraGuideSignSelect = document.getElementById("camera-guide-sign-select");
    this.btnCameraOpenModal = document.getElementById("btn-camera-open-modal");
    this.cameraRefSignTitle = document.getElementById("camera-ref-sign-title");
    this.cameraRefSignDesc = document.getElementById("camera-ref-sign-desc");

    // Initialize WebGL Visualizers immediately if canvas and THREE are ready
    if (this.modalSignCanvas && typeof THREE !== "undefined") {
      this.modalVisualizer3D = new ThreeHandVisualizer(this.modalSignCanvas, {
        width: 280,
        height: 280,
        defaultView: "front",
        onPresetChanged: (view) => {
          if (this.modalViewPresetBtns) {
            this.modalViewPresetBtns.forEach(b => b.classList.toggle("active", b.dataset.view === view));
          }
        }
      });
    }

    if (this.practiceTargetCanvas && typeof THREE !== "undefined") {
      this.practiceVisualizer3D = new ThreeHandVisualizer(this.practiceTargetCanvas, {
        width: 150,
        height: 150,
        defaultView: "isometric",
        scale: 0.95,
        onPresetChanged: (view) => {
          if (this.practiceViewPresetBtns) {
            this.practiceViewPresetBtns.forEach(b => b.classList.toggle("active", b.dataset.pview === view));
          }
        }
      });
    }

    if (this.cameraRefCanvas && typeof THREE !== "undefined") {
      this.cameraRefVisualizer3D = new ThreeHandVisualizer(this.cameraRefCanvas, {
        width: 130,
        height: 130,
        defaultView: "front",
        scale: 0.92
      });
    }
    if (this.modalVisualizer3D) this.modalVisualizer3D.pause();
    if (this.practiceVisualizer3D) this.practiceVisualizer3D.pause();
    this.cameraRefYaw = 0.45;
    this.cameraRefPitch = 0.25;
    this.isCameraRefDragging = false;
    this.cameraRefDragLastX = 0;
    this.cameraRefDragLastY = 0;
    this.activeCameraRefSign = "A";

    // Custom Trainer
    this.customGestureName = document.getElementById("custom-gesture-name");
    this.customVideo = document.getElementById("custom-video");
    this.customCanvas = document.getElementById("custom-canvas");
    this.recordCountdown = document.getElementById("record-countdown");
    this.recordingMeter = document.getElementById("recording-meter");
    this.recordSamplesCount = document.getElementById("record-samples-count");
    this.recordProgressBar = document.getElementById("record-progress-bar");
    this.btnStartRecord = document.getElementById("btn-start-record");
    this.btnTrainCustom = document.getElementById("btn-train-custom");
    this.btnRefreshCustom = document.getElementById("btn-refresh-custom");
    this.customTable = document.getElementById("custom-table");

    // Dictionary
    this.dictSearchInput = document.getElementById("dict-search-input");
    this.filterPills = document.querySelectorAll(".filter-pill");
    this.dictGrid = document.getElementById("dict-grid");

    this.activeJobId = null;
    this.videoSegments = [];
    this.customSamplesRecorded = [];
    this.dictionaryData = [];
  }

  setupEventListeners() {
    this.tabButtons.forEach(btn => {
      btn.addEventListener("click", () => this.switchTab(btn.dataset.tab));
    });

    this.btnCameraToggle.addEventListener("click", () => this.toggleCamera());
    this.btnStartCameraPrompt.addEventListener("click", () => this.startCamera());

    this.toggleMirror.addEventListener("change", (e) => {
      const isMirrored = e.target.checked;
      this.video.classList.toggle("mirrored", isMirrored);
      this.canvas.classList.toggle("mirrored", isMirrored);
    });

    this.sensitivitySlider.addEventListener("input", (e) => {
      this.activeConfidenceThreshold = e.target.value / 100;
      this.sensitivityVal.textContent = `${e.target.value}%`;
    });

    if (this.btnLangAsl) {
      this.btnLangAsl.addEventListener("click", () => this.setLanguageMode("ASL"));
    }
    if (this.btnLangIsl) {
      this.btnLangIsl.addEventListener("click", () => this.setLanguageMode("ISL"));
    }
    if (this.voiceSelect) {
      this.voiceSelect.addEventListener("change", (e) => {
        const locale = this.getSpeechLocale(this.languageMode);
        if (!this.selectedVoiceURIs || typeof this.selectedVoiceURIs !== "object") {
          this.selectedVoiceURIs = {};
        }
        this.selectedVoiceURIs[locale] = e.target.value || "";
        this.populateVoiceOptions();
      });
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis) {
      if (typeof window.speechSynthesis.addEventListener === "function") {
        window.speechSynthesis.addEventListener("voiceschanged", () => this.populateVoiceOptions());
      } else {
        window.speechSynthesis.onvoiceschanged = () => this.populateVoiceOptions();
      }
      this.populateVoiceOptions();
    }

    this.btnTts.addEventListener("click", () => this.speakComposedText());
    if (this.btnReplay) {
      this.btnReplay.addEventListener("click", () => this.replaySpeech());
    }
    this.btnCopy.addEventListener("click", () => this.copyComposedText());
    this.btnClear.addEventListener("click", () => this.clearComposedText());
    this.btnAddSpace.addEventListener("click", () => this.appendChar(" "));
    this.btnBackspace.addEventListener("click", () => this.backspace());
    this.btnPeriod.addEventListener("click", () => this.appendChar(". "));

    this.uploadDropzone.addEventListener("click", () => this.videoFileInput.click());
    this.btnBrowseVideo.addEventListener("click", (e) => {
      e.stopPropagation();
      this.videoFileInput.click();
    });
    this.videoFileInput.addEventListener("change", (e) => this.handleVideoSelected(e));

    ["dragenter", "dragover"].forEach(evt => {
      this.uploadDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        this.uploadDropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach(evt => {
      this.uploadDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        this.uploadDropzone.classList.remove("dragover");
      });
    });
    this.uploadDropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer.files;
      if (files.length > 0) this.uploadVideoFile(files[0]);
    });

    this.btnUploadAnother.addEventListener("click", () => this.resetVideoMode());
    if (this.btnReplayVideo) {
      this.btnReplayVideo.addEventListener("click", () => this.replayVideoTranscript());
    }
    this.btnSpeakVideoTranscript.addEventListener("click", () => this.speakVideoTranscript());

    this.btnExportSrt.addEventListener("click", () => this.downloadSubtitle("srt"));
    this.btnExportVtt.addEventListener("click", () => this.downloadSubtitle("vtt"));
    this.btnExportJson.addEventListener("click", () => this.downloadSubtitle("json"));

    this.btnSkipChallenge.addEventListener("click", () => this.nextPracticeChallenge());
    this.btnNextChallenge.addEventListener("click", () => this.nextPracticeChallenge());

    // Modal Inspector & Practice Guide Buttons
    if (this.modalCloseBtn) {
      this.modalCloseBtn.addEventListener("click", () => this.closeInspectorModal());
    }
    if (this.inspectorModal) {
      this.inspectorModal.addEventListener("click", (e) => {
        if (e.target === this.inspectorModal) this.closeInspectorModal();
      });
    }
    if (this.btnModalPractice) {
      this.btnModalPractice.addEventListener("click", () => {
        if (this.activeInspectedSign) {
          const sign = this.activeInspectedSign;
          this.closeInspectorModal();
          this.switchTab("practice-tab");
          this.setPracticeChallenge(sign);
        }
      });
    }
    if (this.btnViewPracticeGuide) {
      this.btnViewPracticeGuide.addEventListener("click", () => {
        if (this.currentPracticeItem) {
          this.openInspectorModal(this.currentPracticeItem);
        }
      });
    }

    // Initialize 3D Orbit Drag and Animation Controls (Modal, Practice In-Card, and Live Camera)
    this.initModal3DControls();
    this.initPracticeInCard3D();
    this.initCameraRef3D();

    if (this.btnHeader3DGuide) {
      this.btnHeader3DGuide.addEventListener("click", () => {
        const signToInspect = this.activeCameraRefSign || this.currentPracticeItem || "A";
        this.openInspectorModal(signToInspect);
      });
    }

    this.btnStartRecord.addEventListener("click", () => this.startCustomRecording());
    this.btnTrainCustom.addEventListener("click", () => this.saveCustomGesture());
    this.btnRefreshCustom.addEventListener("click", () => this.initCustomGestures());

    this.dictSearchInput.addEventListener("input", () => this.filterDictionary());
    this.filterPills.forEach(pill => {
      pill.addEventListener("click", () => {
        this.filterPills.forEach(p => p.classList.remove("active"));
        pill.classList.add("active");
        this.filterDictionary();
      });
    });

    this.uploadedVideoPlayer.addEventListener("timeupdate", () => this.updateVideoSubtitleOverlay());
  }

  // ================= TAB MANAGEMENT =================
  switchTab(tabId) {
    this.activeTab = tabId;
    this.tabButtons.forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
    this.tabContents.forEach(c => c.classList.toggle("active", c.id === tabId));

    if (this.cameraRefVisualizer3D) {
      if (tabId === "camera-tab") this.cameraRefVisualizer3D.resume();
      else this.cameraRefVisualizer3D.pause();
    }
    if (this.practiceVisualizer3D) {
      if (tabId === "practice-tab") this.practiceVisualizer3D.resume();
      else this.practiceVisualizer3D.pause();
    }

    if (tabId === "camera-tab") {
      this.bindStreamToElement(this.video, this.canvas);
      if (!this.isCameraRunning) this.startCamera();
    } else if (tabId === "practice-tab") {
      this.startPracticeCamera();
      if (!this.currentPracticeItem) this.nextPracticeChallenge();
    } else if (tabId === "custom-tab") {
      this.startCustomCamera();
    }
  }

  bindStreamToElement(videoEl, canvasEl) {
    if (!videoEl) return;
    if (this.stream && videoEl.srcObject !== this.stream) {
      videoEl.srcObject = this.stream;
      videoEl.play().catch(() => {});
      if (canvasEl) {
        canvasEl.width = videoEl.videoWidth || 640;
        canvasEl.height = videoEl.videoHeight || 480;
      }
    }
  }

  // ================= LIVE CAMERA & WEBSOCKET STREAMING =================
  async startCamera() {
    if (this.isCameraRunning && this.stream) {
      this.bindStreamToElement(this.video, this.canvas);
      return;
    }
    try {
      if (!this.stream) {
        this.stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
          audio: false,
        });
      }
      this.video.srcObject = this.stream;
      await this.video.play().catch(() => {});

      const onReady = () => {
        if (this.isCameraRunning) return;
        this.canvas.width = this.video.videoWidth || 640;
        this.canvas.height = this.video.videoHeight || 480;
        this.isCameraRunning = true;
        if (this.cameraPlaceholder) this.cameraPlaceholder.style.display = "none";
        if (this.camToggleIcon) this.camToggleIcon.textContent = "⏹️";
        this.startStreamingLoop();
      };

      if (this.video.readyState >= 1) {
        onReady();
      } else {
        this.video.onloadedmetadata = onReady;
        this.video.onloadeddata = onReady;
      }
    } catch (err) {
      console.error("Camera access error:", err);
      showToast("Could not access camera. Please allow camera permissions.", "error");
    }
  }

  stopCamera() {
    if (this.stream) {
      this.stream.getTracks().forEach(track => track.stop());
      this.stream = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.isCameraRunning = false;
    this.cameraPlaceholder.style.display = "flex";
    this.camToggleIcon.textContent = "▶️";
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  toggleCamera() {
    if (this.isCameraRunning) this.stopCamera();
    else this.startCamera();
  }

  initWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/live-stream`;
    
    try {
      this.ws = new WebSocket(wsUrl);
      this.ws.binaryType = "blob";

      this.ws.onopen = () => {
        const statusEl = document.getElementById("server-status");
        if (statusEl) {
          statusEl.className = "status-indicator online";
          statusEl.querySelector(".status-label").textContent = "AI Live (WebSocket)";
        }
        this.isFrameInFlight = false;
        try {
          this.ws.send(JSON.stringify({ type: "config", language: this.languageMode || "ASL" }));
        } catch (e) {}
      };

      this.ws.onmessage = (event) => {
        const roundTripLatency = Math.round(performance.now() - this.lastFrameSendTime);
        if (this.hudLatency) this.hudLatency.textContent = `${roundTripLatency}ms`;
        this.isFrameInFlight = false;

        try {
          const data = JSON.parse(event.data);
          if (data.type === "sequence_cleared" || data.type === "config_ack") {
            return;
          }
          this.handlePredictionResult(data);
        } catch (e) {
          console.error("Error parsing WS message:", e);
        }
      };

      this.ws.onerror = (err) => {
        console.warn("WebSocket error, resetting in-flight flag:", err);
        this.isFrameInFlight = false;
      };

      this.ws.onclose = () => {
        const statusEl = document.getElementById("server-status");
        if (statusEl) {
          statusEl.className = "status-indicator";
          statusEl.querySelector(".status-label").textContent = "Reconnecting...";
        }
        this.isFrameInFlight = false;
        if (this.isCameraRunning) {
          setTimeout(() => this.initWebSocket(), 1500);
        }
      };
    } catch (e) {
      console.error(e);
    }
  }

  startStreamingLoop() {
    const offscreen = document.createElement("canvas");
    const offCtx = offscreen.getContext("2d");
    offscreen.width = 640;
    offscreen.height = 480;

    let isProcessingFrame = false;

    const render = async (now) => {
      if (!this.isCameraRunning || this.activeTab !== "camera-tab") return;

      this.frameCount++;
      if (now - this.lastFrameTime >= 1000) {
        this.fps = this.frameCount;
        this.frameCount = 0;
        this.lastFrameTime = now;
        if (this.hudFps) this.hudFps.textContent = `${this.fps} FPS`;
      }

      this.drawLandmarks();

      if (!isProcessingFrame && this.video && this.video.readyState >= 2) {
        const timeSinceLastSend = now - this.lastFrameSendTime;
        const minInterval = this.minFrameIntervalMs || 60;

        if (timeSinceLastSend >= minInterval) {
          isProcessingFrame = true;
          this.lastFrameSendTime = now;

          try {
            offCtx.drawImage(this.video, 0, 0, offscreen.width, offscreen.height);
            const base64Data = offscreen.toDataURL("image/jpeg", 0.80);

            const res = await fetch("/api/predict-frame", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                image_base64: base64Data,
                session_id: this.liveSessionId || "live_camera_session",
                language: this.languageMode || "ASL"
              }),
            });

            if (res.ok) {
              const data = await res.json();
              this.handlePredictionResult(data);
              if (this.hudLatency) {
                this.hudLatency.textContent = `${Math.round(performance.now() - now)}ms`;
              }
            }
          } catch (e) {
            console.error("Live predict-frame error:", e);
          } finally {
            isProcessingFrame = false;
          }
        }
      }

      requestAnimationFrame(render);
    };

    requestAnimationFrame(render);
  }

  handlePredictionResult(data) {
    const now = Date.now();

    if (!data.has_hands) {
      this.hasHands = false;
      this.latestLandmarks = null;
      this.secondaryLandmarks = null;
      this.fingerTrailHistory = [];
      this.lastDynamicPrediction = null;
      if (this.hudHand) this.hudHand.textContent = "None";
      this.floatingBadge.style.display = "none";
      this.activeLetterBadge.textContent = "_";
      this.activeLetterConf.textContent = "0%";

      if (!this.handDisappearedTime) {
        this.handDisappearedTime = now;
      }

      // Reset hand presence lock ONLY after hand is missing continuously for at least 600ms
      if (now - this.handDisappearedTime >= 600) {
        this.hasCommittedInCurrentHandPresence = false;
        this.lastCommittedSignName = null;
        this.lastCommittedConf = 0;
      }
      return;
    }

    // Hand detected! Reset disappearance timer
    this.handDisappearedTime = null;
    this.hasHands = true;
    this.latestLandmarks = data.landmarks || null;
    this.secondaryLandmarks = (Array.isArray(data.secondary_landmarks) && data.secondary_landmarks.length >= 21)
      ? data.secondary_landmarks
      : null;
    this.lastDynamicPrediction = data.dynamic_prediction || null;

    if (Array.isArray(this.latestLandmarks) && this.latestLandmarks.length >= 21) {
      const tipIndices = [4, 8, 12, 16, 20];
      this.fingerTrailHistory.push({
        primary: tipIndices.map((idx) => (this.latestLandmarks[idx] ? [this.latestLandmarks[idx][0], this.latestLandmarks[idx][1]] : null)),
        secondary: this.secondaryLandmarks
          ? tipIndices.map((idx) => (this.secondaryLandmarks[idx] ? [this.secondaryLandmarks[idx][0], this.secondaryLandmarks[idx][1]] : null))
          : null,
      });
      if (this.fingerTrailHistory.length > 16) {
        this.fingerTrailHistory.shift();
      }
    }

    if (this.hudHand) {
      const handsCount = Number(data.hands_count || (this.secondaryLandmarks ? 2 : 1));
      this.hudHand.textContent = handsCount > 1
        ? `${data.handedness || "Right"} (2 Hands)`
        : (data.handedness || "Right");
    }

    const sign = data.predicted_sign;
    const conf = data.confidence || 0.0;
    const isStable = data.is_stable;
    const signType = data.sign_type || "alphabet";

    if (sign && sign !== "UNKNOWN" && conf >= 0.35) {
      this.floatingBadge.style.display = "block";
      this.badgeSign.textContent = sign;
      this.badgeConf.textContent = `${Math.round(conf * 100)}%`;
      this.badgeConfFill.style.width = `${Math.round(conf * 100)}%`;
      this.badgeType.textContent = signType.toUpperCase();

      this.activeLetterBadge.textContent = sign;
      this.activeLetterConf.textContent = `${Math.round(conf * 100)}%`;

      // Auto-update Live 3D Sign Reference Guide if in AUTO mode
      if (this.cameraGuideSignSelect && this.cameraGuideSignSelect.value === "AUTO") {
        if (this.activeCameraRefSign !== sign) {
          this.activeCameraRefSign = sign;
          this.renderCameraRef3D();
        }
      }

      if (data.top_predictions && data.top_predictions.length > 0) {
        this.renderConfidenceList(data.top_predictions);
      }

      const timeSinceLastCommit = now - (this.lastCommittedTime || 0);

      // Upgrade/replace transient hand-entry motion commits with target stable signs
      if (this.hasCommittedInCurrentHandPresence) {
        if (timeSinceLastCommit < 2000 && isStable && sign !== this.lastCommittedSignName) {
          const isPrevSingleLetter = (this.lastCommittedSignName && this.lastCommittedSignName.length === 1);
          const isTargetStrongPhrase = ((signType === "phrase" || signType === "dynamic") && conf >= 0.80);

          if (isPrevSingleLetter && isTargetStrongPhrase) {
            this.replaceLastCommittedWord(sign, conf, signType);
            this.lastCommittedSignName = sign;
            this.lastCommittedConf = conf;
            this.lastCommittedTime = now;
          }
        }
        return;
      }

      if (isStable && conf >= Math.max(this.activeConfidenceThreshold, 0.45)) {
        this.hasCommittedInCurrentHandPresence = true;
        this.lastCommittedSignName = sign;
        this.lastCommittedConf = conf;
        this.lastCommittedTime = now;
        this.accumulateSign(sign, signType, conf);
      }
    }
  }

  _drawFingerTrails(w, h) {
    if (!Array.isArray(this.fingerTrailHistory) || this.fingerTrailHistory.length < 2) return;
    const trailColors = [
      FINGER_COLORS.thumb,
      FINGER_COLORS.index,
      FINGER_COLORS.middle,
      FINGER_COLORS.ring,
      FINGER_COLORS.pinky,
    ];
    const totalSteps = this.fingerTrailHistory.length;

    const drawTrailSet = (key, dashed) => {
      this.ctx.save();
      this.ctx.lineCap = "round";
      if (dashed) this.ctx.setLineDash([4, 3]);
      for (let fIdx = 0; fIdx < 5; fIdx++) {
        this.ctx.strokeStyle = trailColors[fIdx];
        for (let i = 1; i < totalSteps; i++) {
          const prevSet = this.fingerTrailHistory[i - 1][key];
          const currSet = this.fingerTrailHistory[i][key];
          const p0 = prevSet && prevSet[fIdx];
          const p1 = currSet && currSet[fIdx];
          if (!p0 || !p1) continue;
          const progress = i / (totalSteps - 1);
          this.ctx.globalAlpha = 0.14 + progress * 0.71;
          this.ctx.lineWidth = (dashed ? 1.2 : 1.5) + progress * 2.0;
          this.ctx.beginPath();
          this.ctx.moveTo(p0[0] * w, p0[1] * h);
          this.ctx.lineTo(p1[0] * w, p1[1] * h);
          this.ctx.stroke();
        }
      }
      this.ctx.restore();
    };

    drawTrailSet("primary", false);
    if (this.secondaryLandmarks) {
      drawTrailSet("secondary", true);
    }
  }

  _drawHandSkeleton(lms, w, h, options = {}) {
    if (!Array.isArray(lms) || lms.length < 21) return;
    const strokeStyle = options.strokeStyle || "rgba(0, 240, 255, 0.9)";
    const shadowColor = options.shadowColor || "#00f0ff";
    const jointColor = options.jointColor || "#00f0ff";
    const tipIndexToColor = {
      4: FINGER_COLORS.thumb,
      8: FINGER_COLORS.index,
      12: FINGER_COLORS.middle,
      16: FINGER_COLORS.ring,
      20: FINGER_COLORS.pinky,
    };

    this.ctx.lineWidth = 3.5;
    this.ctx.strokeStyle = strokeStyle;
    this.ctx.shadowColor = shadowColor;
    this.ctx.shadowBlur = 8;

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const p1 = lms[startIdx];
      const p2 = lms[endIdx];
      if (p1 && p2) {
        this.ctx.beginPath();
        this.ctx.moveTo(p1[0] * w, p1[1] * h);
        this.ctx.lineTo(p2[0] * w, p2[1] * h);
        this.ctx.stroke();
      }
    }

    this.ctx.shadowBlur = 0;
    lms.forEach((lm, idx) => {
      const x = lm[0] * w;
      const y = lm[1] * h;

      this.ctx.beginPath();
      if (tipIndexToColor[idx]) {
        this.ctx.fillStyle = tipIndexToColor[idx];
        this.ctx.arc(x, y, 6.5, 0, 2 * Math.PI);
        this.ctx.fill();
        this.ctx.lineWidth = 2;
        this.ctx.strokeStyle = "#ffffff";
        this.ctx.stroke();
      } else {
        this.ctx.fillStyle = jointColor;
        this.ctx.arc(x, y, 4, 0, 2 * Math.PI);
        this.ctx.fill();
      }
    });
  }

  drawLandmarks() {
    if (this.video && this.video.videoWidth && this.video.videoHeight) {
      if (this.canvas.width !== this.video.videoWidth || this.canvas.height !== this.video.videoHeight) {
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;
      }
    }
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (this.toggleSkeleton && !this.toggleSkeleton.checked) return;
    if (!this.latestLandmarks) return;

    const w = this.canvas.width;
    const h = this.canvas.height;
    this._drawFingerTrails(w, h);
    this._drawHandSkeleton(this.latestLandmarks, w, h, {
      strokeStyle: "rgba(0, 240, 255, 0.9)",
      shadowColor: "#00f0ff",
      jointColor: "#00f0ff",
    });
    if (this.secondaryLandmarks) {
      this._drawHandSkeleton(this.secondaryLandmarks, w, h, {
        strokeStyle: "rgba(155, 93, 229, 0.88)",
        shadowColor: "#9b5de5",
        jointColor: "#9b5de5",
      });
    }
  }

  renderConfidenceList(predictions) {
    const items = this.confidenceList.querySelectorAll(".confidence-item");
    predictions.slice(0, 3).forEach((pred, i) => {
      if (items[i]) {
        const label = pred.label || pred["label"] || "-";
        const pct = Math.round((pred.confidence || pred["confidence"] || 0) * 100);
        items[i].querySelector(".conf-label").textContent = label;
        items[i].querySelector(".conf-pct").textContent = `${pct}%`;
        items[i].querySelector(".progress-bar").style.width = `${pct}%`;
      }
    });
  }

  // ================= SENTENCE COMPOSITION & ACCUMULATOR =================
  _normalizeTokenSignType(signType) {
    const raw = (signType || "letter").toString().trim().toLowerCase();
    const map = {
      alphabet: "letter",
      static_phrase: "phrase",
      custom: "phrase",
      unknown: "control",
    };
    return map[raw] || raw;
  }

  _parseTokensFromText(text) {
    const clean = (text || "").replace(/[.?!]+/g, " ").trim();
    if (!clean) return [];
    return clean.split(/\s+/).filter(Boolean).map(tok => ({
      text: tok.toUpperCase(),
      confidence: 1.0,
      language: this.languageMode || "ASL",
      sign_type: tok.length === 1 ? "letter" : "phrase",
    }));
  }

  _getActiveSequenceTokens() {
    if (this.committedTokens && this.committedTokens.length > 0) {
      return this.committedTokens;
    }
    return this._parseTokensFromText(this.composedSentence);
  }

  async resolveProcessedSentence(tokensInput, language = this.languageMode) {
    const lang = (language || "ASL").toString().trim().toUpperCase();
    if (!tokensInput || tokensInput.length === 0) {
      return "";
    }
    try {
      const res = await fetch("/api/process-sequence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tokens: tokensInput, language: lang }),
      });
      if (res.ok) {
        const data = await res.json();
        if (typeof data.sentence === "string" && data.sentence.trim()) {
          return data.sentence.trim();
        }
      }
    } catch (err) {
      console.warn("Sequence NLP endpoint unavailable, falling back to raw text:", err);
    }
    const rawFallback = tokensInput
      .map(t => (typeof t === "string" ? t : (t.text || "")))
      .filter(Boolean)
      .join(" ")
      .trim();
    return rawFallback;
  }

  getSignTypeBadgeColor(signType) {
    const t = this._normalizeTokenSignType(signType);
    const palette = {
      dynamic: "#ff9f1c",
      letter: "#00f0ff",
      phrase: "#20bf6b",
      number: "#9b5de5",
      control: "#f72585",
      action: "#f72585",
    };
    return palette[t] || "#00f0ff";
  }

  renderProcessedSentenceUI() {
    const processed = (this.processedSentence || "").trim();
    const tokens = this._getActiveSequenceTokens();
    const lastTok = tokens.length > 0 ? tokens[tokens.length - 1] : null;
    const accentColor = lastTok ? this.getSignTypeBadgeColor(lastTok.sign_type) : "#00f0ff";

    // 1. Live Translation panel processed sentence row
    if (this.processedSentenceRow && this.processedSentenceText) {
      if (processed) {
        this.processedSentenceText.textContent = processed;
        this.processedSentenceRow.style.display = "flex";
      } else {
        this.processedSentenceText.textContent = "";
        this.processedSentenceRow.style.display = "none";
      }
    }

    // 2. Clickable 5-finger color-badged token chips (clicking opens 3D Sign Inspector Modal)
    if (this.tokenStreamChips) {
      this.tokenStreamChips.innerHTML = "";
      tokens.forEach(tok => {
        const label = typeof tok === "string" ? tok : tok.text;
        const sType = typeof tok === "string" ? "letter" : tok.sign_type;
        const color = this.getSignTypeBadgeColor(sType);
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "token-chip";
        chip.textContent = label;
        chip.title = `Inspect 3D guide for '${label}'`;
        chip.style.borderColor = color;
        chip.style.color = color;
        chip.addEventListener("click", () => this.openInspectorModal(label));
        this.tokenStreamChips.appendChild(chip);
      });
    }

    // 3. Webcam HUD live subtitle overlay
    if (this.liveSubtitleOverlay && this.liveSubtitleText) {
      const subDisplay = processed || this.composedSentence.trim();
      if (subDisplay && subDisplay !== "Show a sign to begin translating...") {
        this.liveSubtitleText.textContent = subDisplay;
        this.liveSubtitleText.style.borderColor = accentColor;
        this.liveSubtitleOverlay.style.display = "block";
      } else {
        this.liveSubtitleText.textContent = "";
        this.liveSubtitleOverlay.style.display = "none";
      }
    }
  }

  async syncProcessedSentence() {
    const reqId = ++this._sequenceReqCounter;
    const tokens = this._getActiveSequenceTokens();
    if (!tokens || tokens.length === 0) {
      this.processedSentence = "";
      this.renderProcessedSentenceUI();
      return "";
    }
    const sentence = await this.resolveProcessedSentence(tokens, this.languageMode);
    if (reqId === this._sequenceReqCounter) {
      this.processedSentence = sentence;
      this.renderProcessedSentenceUI();
    }
    return sentence;
  }

  _buildCommittedToken(sign, confidence = 1.0, signType = "letter") {
    return {
      text: sign,
      confidence: typeof confidence === "number" ? confidence : 1.0,
      language: this.languageMode || "ASL",
      sign_type: this._normalizeTokenSignType(signType),
      timestamp: Date.now() / 1000,
    };
  }

  accumulateSign(sign, signType, confidence = 1.0) {
    // Ignore UNKNOWN or invalid signs
    if (!sign || sign === "UNKNOWN") return;

    if (sign === "SPACE") {
      this.appendChar(" ");
    } else if (sign === "CLEAR") {
      this.clearComposedText();
    } else if (sign === "BACKSPACE") {
      this.backspace();
    } else {
      if (this.composedSentence === "Show a sign to begin translating...") {
        this.composedSentence = "";
      }
      if (this.composedSentence && !this.composedSentence.endsWith(" ")) {
        this.composedSentence += " ";
      }
      this.composedSentence += sign + " ";
      this.committedTokens.push(this._buildCommittedToken(sign, confidence, signType));
      this.updateSentenceUI();
      this.syncProcessedSentence();
    }
  }

  replaceLastCommittedWord(newSign, confidence = 1.0, signType = "phrase") {
    const oldSign = this.lastCommittedSignName;
    if (!this.composedSentence || this.composedSentence === "Show a sign to begin translating...") {
      this.composedSentence = newSign + " ";
      this.committedTokens = [this._buildCommittedToken(newSign, confidence, signType)];
      this.updateSentenceUI();
      this.syncProcessedSentence();
      return;
    }

    let text = this.composedSentence.trimEnd();

    if (oldSign) {
      const oldSignTrimmed = oldSign.trim();
      if (text.endsWith(oldSignTrimmed)) {
        const prefix = text.slice(0, text.length - oldSignTrimmed.length).trimEnd();
        this.composedSentence = (prefix ? prefix + " " : "") + newSign + " ";
        const upgraded = this._buildCommittedToken(newSign, confidence, signType);
        if (this.committedTokens.length > 0) {
          this.committedTokens[this.committedTokens.length - 1] = upgraded;
        } else {
          this.committedTokens.push(upgraded);
        }
        this.updateSentenceUI();
        this.syncProcessedSentence();
        return;
      }
    }

    // Fallback: strip last space-delimited word if oldSign does not match exact tail
    const lastSpace = text.lastIndexOf(" ");
    if (lastSpace !== -1) {
      this.composedSentence = text.substring(0, lastSpace + 1) + newSign + " ";
    } else {
      this.composedSentence = newSign + " ";
    }
    this.committedTokens = this._parseTokensFromText(this.composedSentence);
    this.updateSentenceUI();
    this.syncProcessedSentence();
  }

  appendChar(char) {
    if (this.composedSentence === "Show a sign to begin translating...") {
      this.composedSentence = "";
    }
    this.composedSentence += char;
    this.updateSentenceUI();
    this.syncProcessedSentence();
  }

  backspace() {
    if (this.composedSentence.length > 0) {
      this.composedSentence = this.composedSentence.slice(0, -1);
      const expectedJoined = this.committedTokens.map(t => t.text).join(" ");
      const trimmedCurrent = this.composedSentence.trim();
      if (this.committedTokens.length > 0 && trimmedCurrent.length < expectedJoined.length) {
        const lastTok = this.committedTokens[this.committedTokens.length - 1].text;
        if (!trimmedCurrent.endsWith(lastTok)) {
          const withoutLast = this.committedTokens.slice(0, -1).map(t => t.text).join(" ");
          if (trimmedCurrent.length <= withoutLast.length) {
            this.committedTokens.pop();
          } else {
            this.committedTokens = this._parseTokensFromText(this.composedSentence);
          }
        }
      }
      this.updateSentenceUI();
      this.syncProcessedSentence();
    }
  }

  _recordSpokenSentence(text, language = this.languageMode, tokenSignature = "") {
    const cleanText = (text || "").trim();
    if (!cleanText) return;
    const lang = (language || "ASL").toString().trim().toUpperCase();
    this.lastSpokenSentence = cleanText;
    this.lastSpokenLanguage = lang;
    this.lastSpokenTokensSignature = tokenSignature;
    if (!Array.isArray(this.speechHistory)) {
      this.speechHistory = [];
    }
    this.speechHistory.push({
      text: cleanText,
      language: lang,
      tokenSignature,
      timestamp: Date.now(),
    });
    if (this.speechHistory.length > 20) {
      this.speechHistory = this.speechHistory.slice(-20);
    }
  }

  async clearComposedText(options = {}) {
    const clearHistory = Boolean(options && options.clearHistory);
    this.composedSentence = "";
    this.committedTokens = [];
    this.processedSentence = "";
    this._sequenceReqCounter++;
    this.hasCommittedInCurrentHandPresence = false;
    this.lastCommittedSignName = null;
    this.lastCommittedConf = 0;
    this.lastCommittedSign = "";
    this.lastCommittedTime = 0;
    this.handDisappearedTime = null;
    if (clearHistory) {
      this.speechHistory = [];
      this.lastSpokenSentence = "";
      this.lastSpokenTokensSignature = "";
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    this.updateSentenceUI();
    showToast("Translation cleared", "info");

    const lang = (this.languageMode || "ASL").toString().trim().toUpperCase();
    if (this.ws && this.ws.readyState === 1) {
      try {
        this.ws.send(JSON.stringify({ type: "clear_sequence", language: lang }));
      } catch (err) {
        console.warn("WebSocket sequence clear failed:", err);
      }
    }
    if (typeof fetch === "function") {
      try {
        await fetch("/api/sequence/clear", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: this.liveSessionId || "live_camera_session",
            language: lang,
          }),
        });
      } catch (err) {
        console.warn("Backend sequence buffer clear unavailable:", err);
      }
    }
  }

  updateSentenceUI() {
    const display = this.composedSentence || "Show a sign to begin translating...";
    this.composedTextEl.textContent = display;
    const words = this.composedSentence.trim().split(/\s+/).filter(Boolean);
    const counter = document.getElementById("stat-words-count");
    if (counter) counter.textContent = `Words: ${words.length}`;
    this.renderProcessedSentenceUI();
  }

  async speakComposedText(toastMessage = null) {
    if (!this.composedSentence || this.composedSentence === "Show a sign to begin translating...") {
      showToast("No translated text to read yet!", "error");
      return false;
    }
    const tokens = this._getActiveSequenceTokens();
    const tokenSig = tokens.map(t => (typeof t === "string" ? t : t.text)).join(" ");
    let finalSentence = "";
    if (tokens.length > 0) {
      const reqId = ++this._sequenceReqCounter;
      finalSentence = await this.resolveProcessedSentence(tokens, this.languageMode);
      if (reqId === this._sequenceReqCounter) {
        this.processedSentence = finalSentence;
        this.renderProcessedSentenceUI();
      }
    } else {
      finalSentence = this.composedSentence.trim();
    }
    const textToSpeak = (finalSentence || this.composedSentence).trim();
    if (!textToSpeak) return false;
    this._recordSpokenSentence(textToSpeak, this.languageMode, tokenSig);
    this.speakText(textToSpeak, null, toastMessage);
    return true;
  }

  async replaySpeech() {
    const hasActiveText = Boolean(
      this.composedSentence && this.composedSentence !== "Show a sign to begin translating..."
    );
    const activeLang = (this.languageMode || "ASL").toString().trim().toUpperCase();
    const lastRecordedLang = (this.lastSpokenLanguage || "ASL").toString().trim().toUpperCase();
    const activeTokens = hasActiveText ? this._getActiveSequenceTokens() : [];
    const currentSig = activeTokens.map(t => (typeof t === "string" ? t : t.text)).join(" ");

    if (
      hasActiveText &&
      (!this.lastSpokenSentence ||
        currentSig !== (this.lastSpokenTokensSignature || "") ||
        activeLang !== lastRecordedLang)
    ) {
      return await this.speakComposedText("Replaying translation 🔁");
    }

    const history = Array.isArray(this.speechHistory) ? this.speechHistory : [];
    const latestEntry = history.length > 0 ? history[history.length - 1] : null;
    const replayText = ((latestEntry && latestEntry.text) || this.lastSpokenSentence || this.processedSentence || "").trim();
    if (replayText) {
      const replayLang = (latestEntry && latestEntry.language) || this.lastSpokenLanguage || activeLang;
      const langOverride = replayLang === "ISL" ? "en-IN" : "en-US";
      this.speakText(replayText, langOverride, "Replaying translation 🔁");
      return true;
    }

    if (hasActiveText) {
      return await this.speakComposedText("Replaying translation 🔁");
    }

    showToast("No sentence available to replay yet!", "error");
    return false;
  }

  async speakVideoTranscript(toastMessage = null) {
    const rawText = (this.videoFullTranscript ? this.videoFullTranscript.textContent : "").trim();
    const hasSegments = this.videoSegments && this.videoSegments.length > 0;
    if (
      (!hasSegments && (!rawText || rawText === "(No gestures detected)" || rawText === "Upload a video to see translation transcript."))
    ) {
      showToast("No video transcript available to read yet!", "error");
      return false;
    }
    const tokens = hasSegments ? this.videoSegments : this._parseTokensFromText(rawText);
    const tokenSig = tokens.map(t => (typeof t === "string" ? t : t.text)).join(" ");
    const finalSentence = await this.resolveProcessedSentence(tokens, this.languageMode);
    if (finalSentence) {
      this.processedVideoTranscript = finalSentence;
      this.updateVideoSubtitleOverlay();
    }
    const textToSpeak = (finalSentence || rawText).trim();
    this._recordSpokenSentence(textToSpeak, this.languageMode, tokenSig);
    this.speakText(textToSpeak, null, toastMessage);
    return true;
  }

  async replayVideoTranscript() {
    if (this.uploadedVideoPlayer) {
      try {
        this.uploadedVideoPlayer.currentTime = 0;
        const playRes = this.uploadedVideoPlayer.play();
        if (playRes && typeof playRes.catch === "function") {
          playRes.catch(() => {});
        }
      } catch (e) {
        // Ignore playback errors when running headless without media playback
      }
    }
    return await this.speakVideoTranscript("Replaying video translation 🔁");
  }

  getSpeechLocale(language = this.languageMode) {
    const norm = (language || "ASL").toString().trim().toUpperCase();
    return norm === "ISL" ? "en-IN" : "en-US";
  }

  _normalizeLocaleTag(tag) {
    return (tag || "").toString().trim().replace(/_/g, "-").toLowerCase();
  }

  getAvailableVoices() {
    if (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      window.speechSynthesis &&
      typeof window.speechSynthesis.getVoices === "function"
    ) {
      const voices = window.speechSynthesis.getVoices();
      return Array.isArray(voices) ? voices : [];
    }
    return [];
  }

  selectPreferredVoice(locale = this.getSpeechLocale(), voices = this.getAvailableVoices()) {
    if (!Array.isArray(voices) || voices.length === 0) {
      return null;
    }
    const targetNorm = this._normalizeLocaleTag(locale || "en-US");
    const parts = targetNorm.split("-").filter(Boolean);
    const baseLang = parts[0] || "en";
    const region = parts[1] || "";

    const voiceMap = this.selectedVoiceURIs && typeof this.selectedVoiceURIs === "object"
      ? this.selectedVoiceURIs
      : {};
    const preferredId = voiceMap[locale] || voiceMap[targetNorm] || "";
    if (preferredId) {
      const explicit = voices.find(v => v && (v.voiceURI === preferredId || v.name === preferredId));
      if (explicit) return explicit;
    }

    const exactMatches = voices.filter(v => v && this._normalizeLocaleTag(v.lang) === targetNorm);
    if (exactMatches.length > 0) {
      return (
        exactMatches.find(v => v.default) ||
        exactMatches.find(v => v.localService) ||
        exactMatches[0]
      );
    }

    if (region) {
      const regionMatches = voices.filter(v => {
        if (!v) return false;
        const norm = this._normalizeLocaleTag(v.lang);
        return norm.startsWith(`${baseLang}-`) && norm.endsWith(`-${region}`);
      });
      if (regionMatches.length > 0) {
        return regionMatches.find(v => v.localService) || regionMatches[0];
      }
    }

    const baseMatches = voices.filter(v => {
      if (!v) return false;
      const norm = this._normalizeLocaleTag(v.lang);
      return norm === baseLang || norm.startsWith(`${baseLang}-`);
    });
    if (baseMatches.length > 0) {
      return (
        baseMatches.find(v => v.default) ||
        baseMatches.find(v => v.localService) ||
        baseMatches[0]
      );
    }

    return null;
  }

  populateVoiceOptions() {
    const lang = (this.languageMode || "ASL").toString().trim().toUpperCase() === "ISL" ? "ISL" : "ASL";
    const locale = this.getSpeechLocale(lang);
    const voices = this.getAvailableVoices();
    const preferredVoice = this.selectPreferredVoice(locale, voices);

    if (this.voiceLocaleBadge) {
      const suffix = preferredVoice && preferredVoice.name ? ` • ${preferredVoice.name}` : "";
      this.voiceLocaleBadge.textContent = `Speech: ${locale} (${lang})${suffix}`;
    }

    if (!this.voiceSelect) return;

    const targetNorm = this._normalizeLocaleTag(locale);
    const baseLang = targetNorm.split("-")[0] || "en";
    const voiceMap = this.selectedVoiceURIs && typeof this.selectedVoiceURIs === "object"
      ? this.selectedVoiceURIs
      : {};
    const savedSelection = voiceMap[locale] || "";

    const matchingVoices = voices
      .filter(v => {
        if (!v || !v.lang) return false;
        const norm = this._normalizeLocaleTag(v.lang);
        return norm === baseLang || norm.startsWith(`${baseLang}-`);
      })
      .sort((a, b) => {
        const aExact = this._normalizeLocaleTag(a.lang) === targetNorm ? 0 : 1;
        const bExact = this._normalizeLocaleTag(b.lang) === targetNorm ? 0 : 1;
        if (aExact !== bExact) return aExact - bExact;
        return (a.name || "").localeCompare(b.name || "");
      });

    this.voiceSelect.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = preferredVoice
      ? `Auto: ${preferredVoice.name} (${preferredVoice.lang})`
      : `Auto Voice (${locale})`;
    this.voiceSelect.appendChild(autoOpt);

    matchingVoices.forEach(v => {
      const opt = document.createElement("option");
      const val = v.voiceURI || v.name || "";
      opt.value = val;
      opt.textContent = `${v.name || val} (${v.lang})`;
      this.voiceSelect.appendChild(opt);
    });

    this.voiceSelect.value = savedSelection && matchingVoices.some(v => (v.voiceURI || v.name) === savedSelection)
      ? savedSelection
      : "";
  }

  async setLanguageMode(language) {
    const normalized = (language || "ASL").toString().trim().toUpperCase() === "ISL" ? "ISL" : "ASL";
    this.languageMode = normalized;

    if (this.btnLangAsl) {
      const isAsl = normalized === "ASL";
      if (this.btnLangAsl.classList && typeof this.btnLangAsl.classList.toggle === "function") {
        this.btnLangAsl.classList.toggle("active", isAsl);
      }
      if (typeof this.btnLangAsl.setAttribute === "function") {
        this.btnLangAsl.setAttribute("aria-pressed", isAsl ? "true" : "false");
      }
    }
    if (this.btnLangIsl) {
      const isIsl = normalized === "ISL";
      if (this.btnLangIsl.classList && typeof this.btnLangIsl.classList.toggle === "function") {
        this.btnLangIsl.classList.toggle("active", isIsl);
      }
      if (typeof this.btnLangIsl.setAttribute === "function") {
        this.btnLangIsl.setAttribute("aria-pressed", isIsl ? "true" : "false");
      }
    }

    this.populateVoiceOptions();

    if (this.ws && this.ws.readyState === 1) {
      try {
        this.ws.send(JSON.stringify({ type: "config", language: normalized }));
      } catch (err) {
        console.warn("WebSocket language sync failed:", err);
      }
    }

    const locale = this.getSpeechLocale(normalized);
    showToast(`Switched to ${normalized} (${locale})`, "info");

    if (
      (this.committedTokens && this.committedTokens.length > 0) ||
      (this.composedSentence && this.composedSentence !== "Show a sign to begin translating...")
    ) {
      await this.syncProcessedSentence();
    }

    if (this.videoSegments && this.videoSegments.length > 0) {
      await this.refreshVideoTranscriptDisplay();
    }
  }

  speakText(text, langOverride = null, toastMessage = null) {
    const cleanText = (text || "").trim();
    if (!cleanText) {
      showToast("No translated text to read yet!", "error");
      return;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const targetLocale = langOverride || this.getSpeechLocale(this.languageMode);
      const utterance = new SpeechSynthesisUtterance(cleanText);
      utterance.lang = targetLocale;
      const matchedVoice = this.selectPreferredVoice(targetLocale);
      if (matchedVoice) {
        utterance.voice = matchedVoice;
      }
      utterance.rate = 0.95;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
      showToast(toastMessage || "Speaking translation 🔊", "success");
    } else {
      showToast("Text-to-speech is not supported on this browser.", "error");
    }
  }

  copyComposedText() {
    const textToCopy = (this.processedSentence || this.composedSentence || "").trim();
    if (!textToCopy || textToCopy === "Show a sign to begin translating...") {
      showToast("Nothing to copy!", "error");
      return;
    }
    navigator.clipboard.writeText(textToCopy).then(() => {
      showToast("Copied to clipboard! 📋", "success");
    });
  }

  // ================= VIDEO FILE UPLOAD & SUBTITLES =================
  handleVideoSelected(e) {
    const file = e.target.files[0];
    if (file) this.uploadVideoFile(file);
  }

  async uploadVideoFile(file) {
    this.uploadDropzone.style.display = "none";
    this.processingPanel.style.display = "flex";
    this.videoProcBar.style.width = "0%";
    this.videoProcPct.textContent = "0%";
    this.procStatusMsg.textContent = "Uploading video file to server...";

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/upload-video", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) throw new Error("Upload failed");

      const data = await response.json();
      this.activeJobId = data.job_id;
      showToast(`Video uploaded: ${file.name}`, "success");
      this.pollVideoProgress(data.job_id);
    } catch (err) {
      console.error(err);
      showToast("Failed to upload video file.", "error");
      this.resetVideoMode();
    }
  }

  async pollVideoProgress(jobId) {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`/api/video-status/${jobId}`);
        if (!res.ok) return;
        const data = await res.json();

        const pct = Math.round(data.progress || 0);
        this.videoProcBar.style.width = `${pct}%`;
        this.videoProcPct.textContent = `${pct}%`;
        this.procStatusMsg.textContent = data.status_message || "Analyzing video frames...";

        if (data.status === "completed") {
          clearInterval(interval);
          this.loadVideoResult(jobId);
        } else if (data.status === "failed") {
          clearInterval(interval);
          showToast(`Processing error: ${data.error}`, "error");
          this.resetVideoMode();
        }
      } catch (e) {
        clearInterval(interval);
      }
    }, 500);
  }

  async loadVideoResult(jobId) {
    try {
      const res = await fetch(`/api/video-result/${jobId}`);
      if (!res.ok) throw new Error("Failed to get result");

      const data = await res.json();
      this.videoSegments = data.segments || [];

      this.processingPanel.style.display = "none";
      this.videoPreviewWrapper.style.display = "block";
      this.videoPlayerActions.style.display = "flex";

      this.uploadedVideoPlayer.src = `/api/video-file/${jobId}`;
      this.uploadedVideoPlayer.load();

      const rawTranscript = (data.full_transcript || "").trim();
      this.rawVideoTranscript = rawTranscript;
      await this.refreshVideoTranscriptDisplay();
      this.renderSegmentsList(this.videoSegments);

      showToast("Translation complete! 🎬", "success");
    } catch (err) {
      console.error(err);
      showToast("Error retrieving video results.", "error");
    }
  }

  async refreshVideoTranscriptDisplay() {
    const rawTranscript = (this.rawVideoTranscript || "").trim();
    const hasSegments = this.videoSegments && this.videoSegments.length > 0;
    let displayTranscript = rawTranscript || "(No gestures detected)";
    if (hasSegments) {
      const processed = await this.resolveProcessedSentence(this.videoSegments, this.languageMode);
      if (processed) {
        displayTranscript = processed;
      }
    }
    this.processedVideoTranscript = displayTranscript;
    if (this.videoFullTranscript) {
      this.videoFullTranscript.textContent = displayTranscript;
    }
    if (this.videoRawGlosses) {
      if (rawTranscript && rawTranscript !== displayTranscript) {
        this.videoRawGlosses.textContent = `Raw glosses: ${rawTranscript}`;
        this.videoRawGlosses.style.display = "block";
      } else {
        this.videoRawGlosses.textContent = "";
        this.videoRawGlosses.style.display = "none";
      }
    }
    if (this.overlaySubText && this.uploadedVideoPlayer) {
      this.updateVideoSubtitleOverlay();
    }
  }

  renderSegmentsList(segments) {
    this.segmentsList.innerHTML = "";
    if (!segments || segments.length === 0) {
      this.segmentsList.innerHTML = '<div class="empty-segments-state">No sign gestures identified in this clip.</div>';
      return;
    }

    segments.forEach(seg => {
      const row = document.createElement("div");
      row.className = "segment-row";
      row.innerHTML = `
        <span class="segment-time">${seg.start_time_srt.slice(3, 8)}</span>
        <span class="segment-text">${seg.text}</span>
        <span class="segment-conf">${Math.round(seg.confidence * 100)}%</span>
      `;
      row.addEventListener("click", () => {
        this.uploadedVideoPlayer.currentTime = seg.start_time;
        this.uploadedVideoPlayer.play();
      });
      this.segmentsList.appendChild(row);
    });
  }

  updateVideoSubtitleOverlay() {
    const curTime = this.uploadedVideoPlayer.currentTime;
    const activeSeg = this.videoSegments.find(s => curTime >= s.start_time && curTime <= s.end_time);

    if (activeSeg) {
      const color = this.getSignTypeBadgeColor(activeSeg.sign_type);
      this.overlaySubText.textContent = activeSeg.text;
      this.overlaySubText.style.borderColor = color;
      this.overlaySubText.style.display = "inline-block";
    } else if (this.processedVideoTranscript && this.videoSegments.length > 0 && !this.uploadedVideoPlayer.paused) {
      this.overlaySubText.textContent = this.processedVideoTranscript;
      this.overlaySubText.style.borderColor = "#20bf6b";
      this.overlaySubText.style.display = "inline-block";
    } else {
      this.overlaySubText.style.display = "none";
    }
  }

  resetVideoMode() {
    if (typeof window !== "undefined" && "speechSynthesis" in window && window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    this.uploadDropzone.style.display = "block";
    this.processingPanel.style.display = "none";
    this.videoPreviewWrapper.style.display = "none";
    this.videoPlayerActions.style.display = "none";
    this.uploadedVideoPlayer.pause();
    this.uploadedVideoPlayer.src = "";
    this.videoSegments = [];
    this.rawVideoTranscript = "";
    this.videoFullTranscript.textContent = "Upload a video to see translation transcript.";
    this.processedVideoTranscript = "";
    if (this.overlaySubText) {
      this.overlaySubText.textContent = "--";
      this.overlaySubText.style.display = "none";
    }
    if (this.videoRawGlosses) {
      this.videoRawGlosses.textContent = "";
      this.videoRawGlosses.style.display = "none";
    }
    this.segmentsList.innerHTML = '<div class="empty-segments-state">No segments detected yet.</div>';
    this.videoFileInput.value = "";
    this.activeJobId = null;
  }

  downloadSubtitle(format) {
    if (!this.activeJobId) {
      showToast("No processed video available to export.", "error");
      return;
    }
    window.location.href = `/api/export-subtitles/${this.activeJobId}?format=${format}`;
  }

  // ================= PRACTICE STUDIO =================
  async startPracticeCamera() {
    if (this.stream) {
      this.bindStreamToElement(this.practiceVideo, this.practiceCanvas);
      this.startPracticeLoop();
      return;
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      this.isCameraRunning = true;
      this.bindStreamToElement(this.practiceVideo, this.practiceCanvas);
      this.startPracticeLoop();
    } catch (err) {
      console.error("Practice camera access error:", err);
      showToast("Please allow camera access for Practice Studio.", "error");
    }
  }

  setPracticeChallenge(targetSign) {
    this.isPracticeSuccess = false;
    this.practiceHoldStart = 0;
    this.currentPracticeItem = targetSign;

    if (this.practiceTargetLetter) this.practiceTargetLetter.textContent = targetSign;
    if (this.practiceTargetName) {
      this.practiceTargetName.textContent = targetSign.length === 1 ? `Letter '${targetSign}'` : `Sign: ${targetSign}`;
    }

    const dictItem = (this.dictionaryData || []).find(d => d.sign === targetSign);
    const fallbackItem = FALLBACK_SIGN_GUIDE[targetSign];
    if (this.practiceTargetDesc) {
      if (dictItem) {
        this.practiceTargetDesc.textContent = `${dictItem.description} (Tip: ${dictItem.tips})`;
      } else if (fallbackItem) {
        this.practiceTargetDesc.textContent = `${fallbackItem.description} (Tip: ${fallbackItem.tips})`;
      } else {
        this.practiceTargetDesc.textContent = `Form the sign for '${targetSign}' clearly in front of the camera.`;
      }
    }

    if (this.practiceMatchPct) this.practiceMatchPct.textContent = "0%";
    if (this.practiceMatchBar) this.practiceMatchBar.style.width = "0%";
    if (this.practiceFeedbackBanner) this.practiceFeedbackBanner.textContent = `Form sign '${targetSign}' in camera view`;

    // Render Canonical Reference Skeleton on Target Canvas in 3D Perspective
    this.renderPractice3D();
  }

  nextPracticeChallenge() {
    const alphabets = "ABCDEFGHIKLMNOPQRSTUVWXY".split("");
    const phrases = ["THANK YOU", "HELLO", "YES", "NO", "PLEASE", "I LOVE YOU", "PEACE", "OKAY", "THUMBS UP", "STOP"];
    const pool = [...alphabets, ...phrases];
    const target = pool[Math.floor(Math.random() * pool.length)];

    this.setPracticeChallenge(target);
  }

  startPracticeLoop() {
    const tempCanvas = document.createElement("canvas");
    const tempCtx = tempCanvas.getContext("2d");
    tempCanvas.width = 256;
    tempCanvas.height = 192;

    let isEvaluating = false;

    const loop = async () => {
      if (this.activeTab !== "practice-tab") return;

      if (!isEvaluating && this.currentPracticeItem && !this.isPracticeSuccess && this.practiceVideo.readyState >= 2) {
        isEvaluating = true;
        tempCtx.drawImage(this.practiceVideo, 0, 0, tempCanvas.width, tempCanvas.height);
        const base64Data = tempCanvas.toDataURL("image/jpeg", 0.50);

        try {
          const res = await fetch("/api/predict-frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              image_base64: base64Data,
              session_id: "practice_studio_session",
              language: this.languageMode || "ASL"
            }),
          });

          if (res.ok) {
            const data = await res.json();
            this.evaluatePracticeMatch(data);
          }
        } catch (e) {}

        isEvaluating = false;
      }

      requestAnimationFrame(loop);
    };

    requestAnimationFrame(loop);
  }

  evaluatePracticeMatch(data) {
    if (!this.practiceCtx) {
      if (this.practiceCanvas) this.practiceCtx = this.practiceCanvas.getContext("2d");
      else return;
    }

    this.practiceCtx.clearRect(0, 0, this.practiceCanvas.width, this.practiceCanvas.height);

    if (!data.has_hands || !this.currentPracticeItem) {
      this.practiceMatchPct.textContent = "0%";
      this.practiceMatchBar.style.width = "0%";
      this.practiceFeedbackBanner.textContent = "Hold hand inside camera view";
      this.practiceHoldStart = 0;
      return;
    }

    // Determine match score for target with canonical aliases
    let matchScore = 0;
    const target = this.currentPracticeItem;
    const pred = data.predicted_sign;

    const SIGN_ALIASES = {
      "PEACE": ["PEACE", "V", "2"],
      "V": ["V", "PEACE", "2"],
      "2": ["2", "V", "PEACE"],
      "OKAY": ["OKAY", "F", "9"],
      "F": ["F", "OKAY", "9"],
      "9": ["9", "F", "OKAY"],
      "STOP": ["STOP", "5", "B"],
      "5": ["5", "STOP"],
      "B": ["B", "4"],
      "4": ["4", "B"],
      "D": ["D", "1"],
      "1": ["1", "D"],
      "O": ["O", "0"],
      "0": ["0", "O"],
      "THUMBS UP": ["THUMBS UP", "A", "YES"]
    };

    const targetAliases = SIGN_ALIASES[target] || [target];

    if (targetAliases.includes(pred)) {
      matchScore = Math.round(data.confidence * 100);
    } else {
      const topList = data.top_predictions || [];
      const matchCandidate = topList.find(p => targetAliases.includes(p.label));
      if (matchCandidate) {
        matchScore = Math.round(matchCandidate.confidence * 100);
      }
    }

    // Draw Skeleton on Practice Canvas (Neon Green if >=60%, Cyan otherwise)
    if (data.landmarks) {
      this.drawPracticeLandmarks(data.landmarks, matchScore >= 60);
    }

    this.practiceMatchPct.textContent = `${matchScore}%`;
    this.practiceMatchBar.style.width = `${matchScore}%`;

    // Match verification threshold (60%)
    if (matchScore >= 60) {
      const now = performance.now();
      if (!this.practiceHoldStart) this.practiceHoldStart = now;

      const holdDuration = now - this.practiceHoldStart;
      this.practiceFeedbackBanner.textContent = `🎯 Great match! Hold for verification... (${matchScore}%)`;

      if (holdDuration >= 700 && !this.isPracticeSuccess) {
        this.isPracticeSuccess = true;
        this.practiceFeedbackBanner.textContent = `🎉 Perfect! Challenge Complete (+10 pts)!`;
        this.practiceScoreVal += 10;
        this.practiceScore.textContent = this.practiceScoreVal;
        showToast(`Correct! +10 Points (${target}) 🌟`, "success");

        setTimeout(() => this.nextPracticeChallenge(), 1400);
      }
    } else {
      this.practiceHoldStart = 0;
      if (pred && pred !== "UNKNOWN") {
        this.practiceFeedbackBanner.textContent = `Detected: '${pred}' (Target: '${target}')`;
      } else {
        this.practiceFeedbackBanner.textContent = `Target sign: '${target}'`;
      }
    }
  }

  drawPracticeLandmarks(landmarks, isMatched = false) {
    if (!this.practiceCtx || !landmarks) return;
    const w = this.practiceCanvas.width;
    const h = this.practiceCanvas.height;

    this.practiceCtx.lineWidth = 3.5;
    this.practiceCtx.strokeStyle = isMatched ? "rgba(16, 185, 129, 0.95)" : "rgba(0, 240, 255, 0.9)";
    this.practiceCtx.shadowColor = isMatched ? "#10b981" : "#00f0ff";
    this.practiceCtx.shadowBlur = 10;

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const p1 = landmarks[startIdx];
      const p2 = landmarks[endIdx];
      if (p1 && p2) {
        this.practiceCtx.beginPath();
        this.practiceCtx.moveTo(p1[0] * w, p1[1] * h);
        this.practiceCtx.lineTo(p2[0] * w, p2[1] * h);
        this.practiceCtx.stroke();
      }
    }

    this.practiceCtx.shadowBlur = 0;
    landmarks.forEach((lm, idx) => {
      const x = lm[0] * w;
      const y = lm[1] * h;

      this.practiceCtx.beginPath();
      if ([4, 8, 12, 16, 20].includes(idx)) {
        this.practiceCtx.fillStyle = isMatched ? "#ffe600" : "#f72585";
        ctxCircle(this.practiceCtx, x, y, 6.5);
      } else {
        this.practiceCtx.fillStyle = isMatched ? "#10b981" : "#00f0ff";
        ctxCircle(this.practiceCtx, x, y, 4);
      }
    });

    function ctxCircle(ctx, x, y, r) {
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  // ================= PRACTICE IN-CARD 3D INTERACTIVE CONTROLS =================
  renderPractice3D(overrideLms = null) {
    const sign = this.currentPracticeItem || "A";

    if (!this.practiceVisualizer3D && this.practiceTargetCanvas && typeof THREE !== "undefined") {
      this.practiceVisualizer3D = new ThreeHandVisualizer(this.practiceTargetCanvas, {
        width: 150,
        height: 150,
        defaultView: "isometric",
        scale: 0.95,
        onPresetChanged: (view) => {
          if (this.practiceViewPresetBtns) {
            this.practiceViewPresetBtns.forEach(b => b.classList.toggle("active", b.dataset.pview === view));
          }
        }
      });
    }

    if (this.practiceVisualizer3D) {
      if (overrideLms) {
        this.practiceVisualizer3D.setSign(overrideLms);
      } else {
        this.practiceVisualizer3D.setSign(sign);
      }
      return;
    }

    // 2D Canvas Fallback
    if (!this.practiceTargetCanvas) return;
    renderReferenceSkeleton(this.practiceTargetCanvas, overrideLms || sign, {
      signName: sign,
      scale: 0.88,
      lineWidth: 3.5,
      tipRadius: 6,
      jointRadius: 4,
      glowBlur: 12,
      yaw: this.practiceYaw,
      pitch: this.practicePitch
    });
  }

  initPracticeInCard3D() {
    // Presets bar in Practice Studio
    if (this.practiceViewPresetBtns) {
      this.practiceViewPresetBtns.forEach(btn => {
        btn.addEventListener("click", () => {
          this.practiceViewPresetBtns.forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          const view = btn.dataset.pview;
          if (this.practiceVisualizer3D) {
            this.practiceVisualizer3D.setViewPreset(view);
          } else {
            if (view === "isometric") {
              this.practiceYaw = 0.50;
              this.practicePitch = 0.28;
            } else if (view === "front") {
              this.practiceYaw = 0.0;
              this.practicePitch = 0.0;
            } else if (view === "side") {
              this.practiceYaw = 1.35;
              this.practicePitch = 0.10;
            }
            this.renderPractice3D();
          }
        });
      });
    }

    // In-card animation toggle
    if (this.btnPracticeAnimToggle) {
      this.btnPracticeAnimToggle.addEventListener("click", () => {
        if (this.practiceVisualizer3D) {
          const isAnim = this.practiceVisualizer3D.toggleAnimation();
          this.btnPracticeAnimToggle.classList.toggle("active", isAnim);
          const icon = this.btnPracticeAnimToggle.querySelector("i");
          if (icon) icon.className = isAnim ? "fas fa-pause" : "fas fa-play";
        } else {
          this.togglePracticeAnimation();
        }
      });
    }
  }

  togglePracticeAnimation() {
    this.practiceAnimActive = !this.practiceAnimActive;
    if (!this.btnPracticeAnimToggle) return;

    if (this.practiceAnimActive) {
      this.btnPracticeAnimToggle.classList.add("active");
      const icon = this.btnPracticeAnimToggle.querySelector("i");
      if (icon) icon.className = "fas fa-pause";
      this.startPracticeAnimLoop();
    } else {
      this.btnPracticeAnimToggle.classList.remove("active");
      const icon = this.btnPracticeAnimToggle.querySelector("i");
      if (icon) icon.className = "fas fa-play";
      if (this.practiceAnimReqId) cancelAnimationFrame(this.practiceAnimReqId);
      this.renderPractice3D();
    }
  }

  startPracticeAnimLoop() {
    this.practiceAnimStartTime = performance.now();
    const targetSign = this.currentPracticeItem || "A";
    const targetLms = getCanonicalLandmarks(targetSign);
    const neutralLms = getNeutralHandLandmarks();
    const cycleDuration = 1800;

    const animStep = (now) => {
      if (!this.practiceAnimActive) return;
      const elapsed = (now - this.practiceAnimStartTime) % cycleDuration;
      const t = elapsed / cycleDuration;
      const currentLms = (typeof getSignKeyframedLandmarks === "function")
        ? getSignKeyframedLandmarks(targetSign, t, neutralLms, targetLms)
        : interpolate3DLandmarks(neutralLms, targetLms, 0.5 - 0.5 * Math.cos(t * Math.PI * 2));

      this.renderPractice3D(currentLms);
      this.practiceAnimReqId = requestAnimationFrame(animStep);
    };

    this.practiceAnimReqId = requestAnimationFrame(animStep);
  }

  // ================= LIVE CAMERA TAB 3D REFERENCE WIDGET =================
  renderCameraRef3D() {
    const sign = this.activeCameraRefSign || "A";

    if (!this.cameraRefVisualizer3D && this.cameraRefCanvas && typeof THREE !== "undefined") {
      this.cameraRefVisualizer3D = new ThreeHandVisualizer(this.cameraRefCanvas, {
        width: 130,
        height: 130,
        defaultView: "front",
        scale: 0.92
      });
    }

    if (this.cameraRefVisualizer3D) {
      this.cameraRefVisualizer3D.setSign(sign);
    } else if (this.cameraRefCanvas) {
      renderReferenceSkeleton(this.cameraRefCanvas, sign, {
        scale: 0.86,
        lineWidth: 3.2,
        tipRadius: 5.5,
        jointRadius: 3.5,
        glowBlur: 10,
        yaw: this.cameraRefYaw,
        pitch: this.cameraRefPitch
      });
    }

    if (this.cameraRefSignTitle) {
      this.cameraRefSignTitle.textContent = sign.length === 1 ? `Letter '${sign}'` : `Sign: ${sign}`;
    }
    if (this.cameraRefSignDesc) {
      const guide = FALLBACK_SIGN_GUIDE[sign];
      this.cameraRefSignDesc.textContent = guide ? guide.description : `Canonical 3D posture for '${sign}'.`;
    }
  }

  initCameraRef3D() {
    if (this.cameraGuideSignSelect) {
      this.cameraGuideSignSelect.addEventListener("change", (e) => {
        const val = e.target.value;
        if (val !== "AUTO") {
          this.activeCameraRefSign = val;
          this.renderCameraRef3D();
        }
      });
    }

    if (this.btnCameraOpenModal) {
      this.btnCameraOpenModal.addEventListener("click", () => {
        this.openInspectorModal(this.activeCameraRefSign || "A");
      });
    }

    // Initial render of camera reference widget
    this.renderCameraRef3D();
  }

  // ================= 3D INTERACTIVE CONTROLS & ANIMATION =================
  initModal3DControls() {
    // 3D Angle Preset Buttons (Front, Side, Top, Isometric Orbit)
    if (this.modalViewPresetBtns) {
      this.modalViewPresetBtns.forEach(btn => {
        btn.addEventListener("click", () => {
          this.modalViewPresetBtns.forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          const view = btn.dataset.view;

          if (this.modalVisualizer3D) {
            this.modalVisualizer3D.setViewPreset(view);
          } else {
            if (view === "front") {
              this.modalYaw = 0.0;
              this.modalPitch = 0.0;
            } else if (view === "side") {
              this.modalYaw = 1.35;
              this.modalPitch = 0.12;
            } else if (view === "top") {
              this.modalYaw = 0.0;
              this.modalPitch = 1.45;
            } else if (view === "isometric") {
              this.modalYaw = 0.65;
              this.modalPitch = 0.40;
            }
            this.redrawModal3D();
          }
        });
      });
    }

    // Animation Formation Toggle
    if (this.btnModalAnimToggle) {
      this.btnModalAnimToggle.addEventListener("click", () => {
        if (this.modalVisualizer3D) {
          const isAnim = this.modalVisualizer3D.toggleAnimation();
          this.btnModalAnimToggle.classList.toggle("active", isAnim);
          const icon = this.btnModalAnimToggle.querySelector("i");
          if (icon) icon.className = isAnim ? "fas fa-pause" : "fas fa-play";
          const label = this.btnModalAnimToggle.querySelector("span") || this.btnModalAnimToggle;
          if (label && label.childNodes.length > 1) {
            label.childNodes[1].textContent = isAnim ? " Pause Guide" : " Play Guide";
          }
        } else {
          this.toggleModalAnimation();
        }
      });
    }
  }

  redrawModal3D() {
    if (!this.modalSignCanvas || !this.activeInspectedSign) return;
    renderReferenceSkeleton(this.modalSignCanvas, this.activeInspectedSign, {
      scale: 0.90,
      lineWidth: 4,
      tipRadius: 7,
      jointRadius: 4.5,
      glowBlur: 14,
      yaw: this.modalYaw,
      pitch: this.modalPitch
    });
  }

  toggleModalAnimation() {
    this.modalAnimActive = !this.modalAnimActive;
    if (!this.btnModalAnimToggle) return;

    if (this.modalAnimActive) {
      this.btnModalAnimToggle.classList.add("active");
      this.btnModalAnimToggle.textContent = "⏸ Pause Guide";
      this.startModalAnimLoop();
    } else {
      this.btnModalAnimToggle.classList.remove("active");
      this.btnModalAnimToggle.textContent = "▶ Play Guide";
      if (this.modalAnimReqId) cancelAnimationFrame(this.modalAnimReqId);
      this.redrawModal3D();
    }
  }

  startModalAnimLoop() {
    this.modalAnimStartTime = performance.now();
    const targetLms = getCanonicalLandmarks(this.activeInspectedSign);
    const neutralLms = getNeutralHandLandmarks();
    const cycleDuration = 1800;

    const animStep = (now) => {
      if (!this.modalAnimActive) return;
      const elapsed = (now - this.modalAnimStartTime) % cycleDuration;
      const t = elapsed / cycleDuration;
      const currentLms = (typeof getSignKeyframedLandmarks === "function")
        ? getSignKeyframedLandmarks(this.activeInspectedSign, t, neutralLms, targetLms)
        : interpolate3DLandmarks(neutralLms, targetLms, 0.5 - 0.5 * Math.cos(t * Math.PI * 2));

      if (this.modalSignCanvas) {
        renderReferenceSkeleton(this.modalSignCanvas, currentLms, {
          scale: 0.90,
          lineWidth: 4,
          tipRadius: 7,
          jointRadius: 4.5,
          glowBlur: 14,
          yaw: this.modalYaw,
          pitch: this.modalPitch
        });
      }

      this.modalAnimReqId = requestAnimationFrame(animStep);
    };

    this.modalAnimReqId = requestAnimationFrame(animStep);
  }

  // ================= SIGN INSPECTOR MODAL =================
  openInspectorModal(itemOrSign) {
    if (!this.inspectorModal) return;

    let sign = "";
    let canonicalRenderSign = "A";
    let category = "Alphabet";
    let description = "";
    let tips = "";
    let keypoints = null;

    if (typeof itemOrSign === "string") {
      sign = itemOrSign.toUpperCase().trim();
      const fromDict = (this.dictionaryData || []).find(d => d.sign === sign);
      const fromFallback = FALLBACK_SIGN_GUIDE[sign];
      const fromDynamic = (typeof DYNAMIC_COMPOUND_GUIDES !== "undefined") ? DYNAMIC_COMPOUND_GUIDES[sign] : null;

      if (fromDict || fromFallback) {
        canonicalRenderSign = sign;
        category = (fromDict && fromDict.category) || (fromFallback && fromFallback.category) || (sign.length === 1 ? "Alphabet" : "Phrase");
        description = (fromDict && fromDict.description) || (fromFallback && fromFallback.description) || `Standard ASL sign formation for '${sign}'.`;
        tips = (fromDict && fromDict.tips) || (fromFallback && fromFallback.tips) || "Practice steady hand placement in front of the camera.";
        keypoints = fromFallback ? fromFallback.keypoints : null;
      } else if (fromDynamic) {
        canonicalRenderSign = fromDynamic.fallbackCanonicalSign || "HELLO";
        category = fromDynamic.category || "Dynamic Phrase";
        description = fromDynamic.description;
        tips = fromDynamic.tips;
        keypoints = fromDynamic.keypoints || null;
      } else if (sign.includes(" ")) {
        const parts = sign.split(/\s+/).filter(Boolean);
        const leadPart = parts.find(p => FALLBACK_SIGN_GUIDE[p] || (typeof DYNAMIC_COMPOUND_GUIDES !== "undefined" && DYNAMIC_COMPOUND_GUIDES[p])) || parts[0];
        const leadDyn = (typeof DYNAMIC_COMPOUND_GUIDES !== "undefined") ? DYNAMIC_COMPOUND_GUIDES[leadPart] : null;
        const leadStatic = FALLBACK_SIGN_GUIDE[leadPart];
        canonicalRenderSign = (leadDyn && leadDyn.fallbackCanonicalSign) || (leadStatic ? leadPart : "HELLO");
        category = "Compound Sequence";
        description = `Compound sequence (${parts.join(" + ")}): ${((leadDyn && leadDyn.description) || (leadStatic && leadStatic.description) || "Sign each token sequentially with a clear pause.")}`;
        tips = "Transition smoothly between component signs and hold briefly at phrase boundaries.";
        keypoints = (leadDyn && leadDyn.keypoints) || (leadStatic && leadStatic.keypoints) || null;
      } else {
        canonicalRenderSign = sign || "A";
        category = sign.length === 1 ? "Alphabet" : "Phrase";
        description = `Standard sign formation for '${sign}'.`;
        tips = "Practice steady hand placement in front of the camera.";
      }
    } else if (itemOrSign && typeof itemOrSign === "object") {
      sign = (itemOrSign.sign || "").toUpperCase().trim();
      const fromFallback = FALLBACK_SIGN_GUIDE[sign];
      const fromDynamic = (typeof DYNAMIC_COMPOUND_GUIDES !== "undefined") ? DYNAMIC_COMPOUND_GUIDES[sign] : null;
      canonicalRenderSign = fromFallback ? sign : ((fromDynamic && fromDynamic.fallbackCanonicalSign) || sign || "A");
      category = itemOrSign.category || (fromFallback && fromFallback.category) || (fromDynamic && fromDynamic.category) || "Alphabet";
      description = itemOrSign.description || (fromFallback && fromFallback.description) || (fromDynamic && fromDynamic.description) || "";
      tips = itemOrSign.tips || (fromFallback && fromFallback.tips) || (fromDynamic && fromDynamic.tips) || "";
      keypoints = (fromFallback && fromFallback.keypoints) || (fromDynamic && fromDynamic.keypoints) || null;
    }

    this.activeInspectedSign = canonicalRenderSign;

    if (this.modalSignTitle) {
      this.modalSignTitle.textContent = sign.length === 1 ? `Letter '${sign}'` : `Sign: ${sign}`;
    }
    if (this.modalSignCategory) this.modalSignCategory.textContent = category;
    if (this.modalSignDesc) this.modalSignDesc.textContent = description;
    if (this.modalSignTips) this.modalSignTips.textContent = `💡 ${tips}`;

    // Reset 3D view angles to front
    if (this.modalViewPresetBtns) {
      this.modalViewPresetBtns.forEach(b => {
        b.classList.toggle("active", b.dataset.view === "front");
      });
    }

    // Render Color-Coded 5-Finger Keypoint Badges
    if (this.modalKeypointsList) {
      this.modalKeypointsList.innerHTML = "";
      const defaultKeypoints = [
        { finger: "Thumb", state: "Positioned per sign" },
        { finger: "Index", state: "Positioned per sign" },
        { finger: "Middle", state: "Positioned per sign" },
        { finger: "Ring", state: "Positioned per sign" },
        { finger: "Pinky", state: "Positioned per sign" }
      ];
      const kps = keypoints || (FALLBACK_SIGN_GUIDE[sign] && FALLBACK_SIGN_GUIDE[sign].keypoints) || defaultKeypoints;
      const fingerColorMap = {
        "Thumb": FINGER_COLORS.thumb,
        "Index": FINGER_COLORS.index,
        "Middle": FINGER_COLORS.middle,
        "Ring": FINGER_COLORS.ring,
        "Pinky": FINGER_COLORS.pinky
      };

      kps.forEach(kp => {
        const color = fingerColorMap[kp.finger] || "#00f0ff";
        const tag = document.createElement("span");
        tag.className = "kpoint-tag";
        tag.style.borderLeft = `3px solid ${color}`;
        tag.innerHTML = `<strong style="color: ${color};">${kp.finger}:</strong> ${kp.state}`;
        this.modalKeypointsList.appendChild(tag);
      });
    }

    this.inspectorModal.style.display = "flex";

    // Initialize WebGL Visualizer if not yet created
    if (!this.modalVisualizer3D && this.modalSignCanvas && typeof THREE !== "undefined") {
      this.modalVisualizer3D = new ThreeHandVisualizer(this.modalSignCanvas, {
        width: 280,
        height: 280,
        defaultView: "front",
        onPresetChanged: (view) => {
          if (this.modalViewPresetBtns) {
            this.modalViewPresetBtns.forEach(b => b.classList.toggle("active", b.dataset.view === view));
          }
        }
      });
    }

    if (this.modalVisualizer3D) {
      this.modalVisualizer3D.resume();
      this.modalVisualizer3D.setSign(sign);
      this.modalVisualizer3D.setViewPreset("front");
    } else {
      this.redrawModal3D();
    }
  }

  closeInspectorModal() {
    if (this.inspectorModal) {
      this.inspectorModal.style.display = "none";
    }
    if (this.modalVisualizer3D) {
      if (this.modalVisualizer3D.isAnimating) {
        this.modalVisualizer3D.toggleAnimation();
      }
      this.modalVisualizer3D.pause();
    }
    if (this.modalAnimActive) {
      this.modalAnimActive = false;
      if (this.modalAnimReqId) cancelAnimationFrame(this.modalAnimReqId);
    }
    if (this.btnModalAnimToggle) {
      this.btnModalAnimToggle.classList.remove("active");
      const icon = this.btnModalAnimToggle.querySelector("i");
      if (icon) icon.className = "fas fa-play";
    }
  }

  // ================= CUSTOM GESTURE TRAINER =================
  async startCustomCamera() {
    if (this.stream) {
      this.bindStreamToElement(this.customVideo, this.customCanvas);
      return;
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      this.isCameraRunning = true;
      this.bindStreamToElement(this.customVideo, this.customCanvas);
    } catch (e) {
      console.error(e);
    }
  }

  async startCustomRecording() {
    const name = this.customGestureName.value.trim();
    if (!name || name.length < 2) {
      showToast("Please enter a gesture name (at least 2 letters)", "error");
      return;
    }

    this.btnStartRecord.disabled = true;
    this.customSamplesRecorded = [];
    this.recordCountdown.style.display = "block";

    for (let count = 3; count > 0; count--) {
      this.recordCountdown.textContent = count;
      await new Promise(r => setTimeout(r, 800));
    }
    this.recordCountdown.style.display = "none";
    this.recordingMeter.style.display = "block";

    const tempCanvas = document.createElement("canvas");
    const tempCtx = tempCanvas.getContext("2d");
    tempCanvas.width = 256;
    tempCanvas.height = 192;

    const totalSamplesNeeded = 30;

    for (let i = 0; i < totalSamplesNeeded; i++) {
      tempCtx.drawImage(this.customVideo, 0, 0, tempCanvas.width, tempCanvas.height);
      const b64 = tempCanvas.toDataURL("image/jpeg", 0.55);

      try {
        const res = await fetch("/api/predict-frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: b64 }),
        });

        if (res.ok) {
          const data = await res.json();
          if (data.has_hands && data.landmarks) {
            this.customSamplesRecorded.push(data.landmarks);
          }
        }
      } catch (e) {}

      const pct = Math.round(((i + 1) / totalSamplesNeeded) * 100);
      this.recordProgressBar.style.width = `${pct}%`;
      this.recordSamplesCount.textContent = `${this.customSamplesRecorded.length} / ${totalSamplesNeeded}`;
      await new Promise(r => setTimeout(r, 60));
    }

    this.btnStartRecord.disabled = false;
    if (this.customSamplesRecorded.length >= 10) {
      this.btnTrainCustom.disabled = false;
      showToast(`Captured ${this.customSamplesRecorded.length} frames! Click Train & Save.`, "success");
    } else {
      showToast("Hand was not clearly detected in enough frames. Please retry.", "error");
    }
  }

  async saveCustomGesture() {
    const name = this.customGestureName.value.trim().toUpperCase();
    if (!name || this.customSamplesRecorded.length < 5) return;

    try {
      const res = await fetch("/api/custom-gesture/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gesture_name: name,
          landmarks_batch: this.customSamplesRecorded,
        }),
      });

      if (res.ok) {
        showToast(`Gesture '${name}' trained and saved! ⚡`, "success");
        this.customGestureName.value = "";
        this.btnTrainCustom.disabled = true;
        this.recordingMeter.style.display = "none";
        this.initCustomGestures();
      }
    } catch (e) {
      showToast("Failed to save custom gesture.", "error");
    }
  }

  async initCustomGestures() {
    try {
      const res = await fetch("/api/custom-gesture/list");
      if (res.ok) {
        const data = await res.json();
        this.renderCustomTable(data.gestures || []);
      }
    } catch (e) {}
  }

  renderCustomTable(gestures) {
    this.customTable.innerHTML = "";
    if (gestures.length === 0) {
      this.customTable.innerHTML = '<div class="table-empty">No custom gestures recorded yet. Record one to test!</div>';
      return;
    }

    gestures.forEach(g => {
      const row = document.createElement("div");
      row.className = "custom-row";
      row.innerHTML = `
        <span class="custom-name">${g.name}</span>
        <span class="custom-samples">${g.samples_count} samples</span>
        <button class="action-btn danger" data-name="${g.name}">🗑️ Delete</button>
      `;
      row.querySelector("button").addEventListener("click", async () => {
        await fetch(`/api/custom-gesture/${g.name}`, { method: "DELETE" });
        showToast(`Deleted ${g.name}`, "info");
        this.initCustomGestures();
      });
      this.customTable.appendChild(row);
    });
  }

  // ================= ASL DICTIONARY & GUIDE =================
  async initDictionary() {
    try {
      const res = await fetch("/api/dictionary");
      if (res.ok) {
        const data = await res.json();
        this.dictionaryData = data.dictionary || [];
        this.renderDictionary(this.dictionaryData);
        // If practice challenge is currently active, sync description from loaded dictionary
        if (this.currentPracticeItem && this.practiceTargetDesc) {
          const dictItem = this.dictionaryData.find(d => d.sign === this.currentPracticeItem);
          if (dictItem) {
            this.practiceTargetDesc.textContent = `${dictItem.description} (Tip: ${dictItem.tips})`;
          }
        }
      }
    } catch (e) {
      console.error(e);
    }
  }

  renderDictionary(items) {
    this.dictGrid.innerHTML = "";
    items.forEach(item => {
      const card = document.createElement("div");
      card.className = "dict-card";
      card.innerHTML = `
        <div class="dict-card-top">
          <span class="dict-sign-title">${item.sign}</span>
          <span class="dict-cat-tag">${item.category}</span>
        </div>
        <div class="dict-visualizer-box">
          <canvas class="dict-visualizer-canvas" width="130" height="130" data-sign="${item.sign}"></canvas>
          <span class="dict-vis-overlay-hint">Click to Inspect</span>
        </div>
        <p class="dict-desc">${item.description}</p>
        <p class="dict-tip">💡 ${item.tips}</p>
      `;

      // Click card to open full-screen inspector modal
      card.addEventListener("click", () => this.openInspectorModal(item));

      this.dictGrid.appendChild(card);

      // Render the canonical 3D skeleton on the card's canvas with perspective angle
      const canvasEl = card.querySelector(".dict-visualizer-canvas");
      if (canvasEl) {
        renderReferenceSkeleton(canvasEl, item.sign, {
          scale: 0.82,
          lineWidth: 2.5,
          tipRadius: 4.5,
          jointRadius: 3,
          glowBlur: 6,
          yaw: 0.35,
          pitch: 0.18
        });
      }
    });
  }

  filterDictionary() {
    const query = (this.dictSearchInput.value || "").toLowerCase().trim();
    const activeFilterBtn = document.querySelector(".filter-pill.active");
    const activeCat = activeFilterBtn ? activeFilterBtn.dataset.filter : "all";

    const filtered = this.dictionaryData.filter(item => {
      const matchesQuery = item.sign.toLowerCase().includes(query) || item.description.toLowerCase().includes(query);
      const matchesCat = activeCat === "all" || item.category === activeCat;
      return matchesQuery && matchesCat;
    });

    this.renderDictionary(filtered);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  // ================= THEME INITIALIZATION =================
  const themeToggleBtn = document.getElementById("theme-toggle-btn");
  const themeIcon = document.getElementById("theme-icon");
  const rootElement = document.documentElement; // <html> tag
  
  // Load saved theme (default to light)
  const savedTheme = localStorage.getItem("unmute-theme") || "light";
  if (savedTheme === "dark") {
    rootElement.setAttribute("data-theme", "dark");
    if (themeIcon) themeIcon.textContent = "☀️";
  } else {
    rootElement.removeAttribute("data-theme");
    if (themeIcon) themeIcon.textContent = "🌙";
  }

  // Toggle Listener
  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      if (rootElement.getAttribute("data-theme") === "dark") {
        rootElement.removeAttribute("data-theme");
        localStorage.setItem("unmute-theme", "light");
        themeIcon.textContent = "🌙";
      } else {
        rootElement.setAttribute("data-theme", "dark");
        localStorage.setItem("unmute-theme", "dark");
        themeIcon.textContent = "☀️";
      }
    });
  }

  window.app = new UnmuteApp();
});

if (typeof module !== "undefined" && module.exports) {
  module.exports = { UnmuteApp };
}
