

from stt_eval.text_normalize import normalize_for_wer_ground_truth

raw = "Hi William. How are you today? Oh, I'm okay. Apart from this plane. I just can't get comfortable. all right, is it okay if I ask you some questions about the pain, Yeah, sure. First, can you tell me where the pain is? It's in my lower back right here at the base of the spine. I had a bike accident, a few years ago and hurt my back and my right hip, I see. So is the pain in your back and your hip Know, I've only got back pain now my hips. Okay, but I've had back pain for years now. What type of pain is it? I'm sorry, I don't understand what you mean. It's back pain. Yes, I understand but I was trying to find out if it's a sharp pain or a dull ache. If you have a sharp pain, it is usually a short term pain, whereas a dull Lake can be a type of chronic pain. All right, I understand what you're asking now. It's mostly a delay except if I moved suddenly or try to pick up something heavy, then I get a sharp pain. He said you're back is hurting now, right? Yes. It's quite painful. I couldn't stay in bed any longer."
gt = normalize_for_wer_ground_truth(raw)
print(gt)
