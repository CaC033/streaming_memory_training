# 两类难题的案例集（第 13 轮输入，2026-11-01）

## 2a：全存答错、只给答案片段答对（被长视频干扰）（121 题）
- 题型：{'entity recognition': 52, 'event understanding': 42, 'key information retrieval': 16, 'temporal grounding': 5, 'reasoning': 3, 'summarization': 3}
- 答案时段长度中位 10 秒（>120 秒的占 0.13）；距提问中位 34 分钟；视频长度中位 61 分钟
- 只给答案片段时把 1 fps 320×240 换成 2 fps 448×336：90/105 题答对（86%）
- 高清 16 秒描述（1152×640）在答案时段里写出正确选项的词：17%（错误选项的平均匹配率 8%，作对照）；有描述的题 121

### 案例（不列选项，只列正确答案）
1. [entity recognition] 问题：Who rescues the orange calabash boy and the grandfather
   正确答案：The pangolin
   视频 83 分钟；答案时段 1643–1672 秒（长 29 秒），距提问 56 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1632-1648s] In a dimly lit cave, an animated scene unfolds featuring a young boy with a determined expression and an elderly man with a white beard. The boy, dressed in traditional attire, is seen interacting with the older man, who appears to be offering guidance or comfort. As they converse, a mysterious red creature emerges from the shadows, adding an element of intrigue to their interaction. The setting's rocky walls | [1648-1664s] In a dimly lit cave, an elderly man with a white beard and a young boy are seen interacting with a small pink creature. The man gently holds the creature while the boy looks on curiously. The scene captures a moment of connection between the characters and th
2. [temporal grounding] 问题：At 42:40, why does the referee separate the two?
   正确答案：Because someone faints
   视频 46 分钟；答案时段 2560–2560 秒（长 0 秒），距提问 3 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 0，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2544-2560s] In a UFC match, two fighters are engaged in a ground-and-pound sequence within the octagon. The fighter on top is delivering punches to his opponent, who is lying on his back and attempting to defend himself. The scene captures the intensity of the fight, with visible blood on the face of the fighter on the bottom. | [2560-2576s] In a UFC match, two fighters are seen grappling on the ground with a referee closely monitoring the action. The fighter in white manages to gain the upper hand, leading to a dramatic moment where he is declared the winner by the referee. The victorious fighter celebrates with his opponent, showcasing sportsmanship amidst the intense competition.
3. [reasoning] 问题：Why does Miracle's owner play a video clip?
   正确答案：To explain why Miracle's owner have over 40 dogs
   视频 102 分钟；答案时段 2804–2938 秒（长 134 秒），距提问 53 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2784-2800s] In a dimly lit room, a group of people are seated at a table with microphones and water bottles in front of them. A woman in a red dress stands up and walks towards the camera, while another woman in a black dress sits next to her. The setting appears to be a formal event or gathering, with an audience visible in the background. | [2800-2816s] In a brightly lit stage setting, a man in a white shirt is seated while a woman in red stands beside him. The scene transitions to show a large screen displaying an image of a dog named Miracle, who has been part of a family for six years. Two men are seen sitting on the floor next to the dog, engaging with it affectionately. | [2816-2832s
4. [event understanding] 问题：What does the couple do after boy, cat, and dog carrying treasure chest, shovel and pickaxe back?
   正确答案：They wash dishes
   视频 53 分钟；答案时段 530–573 秒（长 43 秒），距提问 44 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 1
   高清描述（答案时段 ±8 秒）：[512-528s] In a dark, rainy forest setting, an animated scene unfolds featuring a man in a yellow raincoat and hat, accompanied by a young girl with red hair, a white cat, and a brown dog. The man is seen holding a flashlight and interacting with the girl, who holds a small black object. As they move through the rain, the group appears to be on an adventure, with the man | [528-544s] In a brightly colored kitchen with red cabinets and yellow tiled walls, two animated characters are engaged in dishwashing. The woman, wearing glasses and a pink shirt, is drying dishes at the counter while the man, dressed in a green sweater, washes dishes at the sink. Various kitchen utensils hang on the wall 
5. [key information retrieval] 问题：What's the time on the clock at 22:35?
   正确答案：4:46
   视频 36 分钟；答案时段 1355–1355 秒（长 0 秒），距提问 13 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 0，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1344-1360s] In a cozy, well-lit room, a person is seen painting delicate floral designs on white cards using small bottles of paint. The setting includes a wooden dresser adorned with a vase of flowers and a lit candle, creating a serene atmosphere. A wall clock shows the time as 10:10, adding to the tranquil ambiance of the scene. | [1360-1376s] A woman in a cozy sweater adjusts the thermostat on her wall, setting it to 22 degrees. She then moves to a table where she stirs a mixture in a glass cup and begins working with various art supplies, including paint bottles and floral designs.
6. [summarization] 问题：Summarize the scoring in the first game of the first set?
   正确答案：The American team scores the first point first, then the Swiss team scores two points, but in the end the American team won the game with three consecutive points
   视频 47 分钟；答案时段 0–210 秒（长 210 秒），距提问 43 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 0，答案条目放大 1
   高清描述（答案时段 ±8 秒）：[0-16s] In a tennis match held in Perth, two teams are competing on a blue court. The first team consists of a man and a woman, while the second team includes another man and woman. The scoreboard indicates that it is the beginning of the match with a score of 0-0. The players are actively engaged in the game, moving around the court and hitting the ball back and forth. The | [16-32s] In a tennis match held in Perth, two teams of players are engaged in an intense game on a blue court. The players, dressed in athletic attire, skillfully maneuver around the court, hitting the ball back and forth over the net. The audience, seated in the stands, watches attentively as the players demonstrate th
7. [entity recognition] 问题：How much does the man with a long nose get paid?
   正确答案：A gold coin
   视频 30 分钟；答案时段 1181–1190 秒（长 9 秒），距提问 11 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1168-1184s] In a dimly lit room, several puppets are gathered around a table filled with various objects such as plates, cups, and papers. One puppet, dressed in a black outfit with a striped hat, is seen interacting with another puppet who has long white hair and wears a colorful costume. The puppets appear to be engaged in a lively conversation or performance, moving their arms and heads expressively. | [1184-1200s] In a dimly lit room, two puppets engage in an animated conversation. One puppet, dressed in dark clothing with white gloves, gestures expressively while holding a small object. The other puppet, adorned with long white hair and wearing a fur-lined outfit, listens intently and 
8. [temporal grounding] 问题：What happens from 110:35-110:44?
   正确答案：The witch takes the mermaid away
   视频 126 分钟；答案时段 6635–6644 秒（长 9 秒），距提问 15 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[6624-6640s] In a theatrical setting, a group of performers dressed in period costumes are on stage with a backdrop that reads "Lil Contest." The scene is illuminated by colorful stage lights, and the performers engage in choreographed movements, including dancing and interacting with each other. A central figure in a black dress appears to be leading the performance, while others around her participate in the act, creating a lively and dynamic | [6640-6656s] In a dimly lit theater, performers dressed in elaborate costumes engage in a dynamic dance routine on stage. The backdrop features abstract, swirling patterns illuminated by vibrant blue and purple lights, enhancing the dramatic atmosph
9. [reasoning] 问题：Why are the mother and child, who line in front of the protagonist, unable to enter the city?
   正确答案：They do not bribe the guard
   视频 61 分钟；答案时段 1175–1220 秒（长 45 秒），距提问 41 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1152-1168s] In a snowy forest setting, a character wearing a wide-brimmed hat and glasses stands still, gazing into the distance. The scene transitions to reveal a panoramic view of a snow-covered town with traditional architecture, including pagodas, under a twilight sky with falling snowflakes. | [1168-1184s] In a snowy, traditional Japanese village, a man in a wide-brimmed hat and cloak stands on a hill overlooking the town, which is dotted with snow-covered rooftops and a prominent pagoda. The scene transitions to a bustling street where villagers, some wearing straw hats, navigate through the snow alongside wooden carts and barrels. A group of people, including a young boy in a red rob
10. [event understanding] 问题：What does the queen do to the little boy after bringing him to the wild?
   正确答案：She hugs him
   视频 71 分钟；答案时段 990–999 秒（长 9 秒），距提问 54 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[976-992s] In a snowy, nighttime setting, a young boy sits on a sled while a man in a white hat and coat stands nearby. The scene transitions to show snow-covered trees and a bird flying through the air, before returning to the boy on the sled and the man standing beside him. | [992-1008s] In a nighttime setting, a large, white, ghostly figure with a pointed hat and blue accents is seen holding a small child dressed in brown clothing. The child appears to be shivering or cold, as indicated by their huddled posture and the visible breath in the air. The ghostly figure seems to be comforting or protecting the child, gently cradling them while they sit on what looks
11. [key information retrieval] 问题：What is Andy's top speed while testing the sports car?
   正确答案：304.77 MPH
   视频 49 分钟；答案时段 1295–1414 秒（长 119 秒），距提问 26 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1280-1296s] In the video, a man named Andy Wallace, identified as a test driver, is seen standing outdoors in a rural setting with vineyards and hills in the background. He is dressed in a dark jacket over a white shirt and appears to be speaking or presenting, gesturing with his hands. Behind him, a sleek black sports car, likely a Bugatti given its distinctive front grille design, is parked | [1296-1312s] In a racing pit stop, a team of mechanics works efficiently around a sleek black and orange Bugatti car. The scene opens with a view of the windsock fluttering in the breeze, setting the stage for high-speed action. As the camera pans to the pit area, we see the crew members focused on t
12. [summarization] 问题：What happens between 22:17-42:05?
   正确答案：Reporter spends three months with the Penan people, learning about their history, lifestyle, how to hunt, how to use darts, and also recorded the lifestyle of some Penan people living in the village
   视频 52 分钟；答案时段 1337–2525 秒（长 1188 秒），距提问 10 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1328-1344s] The video begins with a view of a long, red building on stilts surrounded by lush greenery and palm trees, set against a backdrop of a mountain. The scene then transitions to a river where several people are seen in small boats, paddling through the water. The final scene shows a black dog sitting on a wooden porch with its puppies, creating a peaceful and serene atmosphere throughout the video. | [1344-1360s] The video opens with a serene view of a long, two-story wooden building set against a backdrop of lush greenery and mountains. Inside, a group of children is gathered on the floor, engrossed in watching videos on their tablets. The scene then shifts to a woman sitting on t
13. [entity recognition] 问题：How many male singers are there in the tenth song of the video?
   正确答案：3
   视频 60 分钟；答案时段 1324–1384 秒（长 60 秒），距提问 37 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1312-1328s] In a dimly lit stage setting, four individuals are performing on "The Voice" show, illuminated by blue spotlights and surrounded by an audience. The performers, dressed in stylish attire, sing passionately into microphones while the crowd claps along enthusiastically. The atmosphere is electric, with dynamic lighting effects enhancing the performance. | [1328-1344s] In a dimly lit stage setting, four individuals are performing on "The Voice," as indicated by the logo in the corner of the screen. The performers, dressed in stylish outfits, sing passionately into microphones while being illuminated by dynamic blue and white stage lights. The audience is visibly engaged, clapping a
14. [temporal grounding] 问题：What color is the hair of the Black man at 19:13 in the video?
   正确答案：Golden
   视频 60 分钟；答案时段 1153–1153 秒（长 0 秒），距提问 41 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1136-1152s] In a brightly lit studio setting, four judges are seated in large red chairs on a stage with a modern design featuring illuminated panels and the show's logo. The judges, dressed in formal attire, engage in conversation while holding microphones, indicating an interactive segment of the show. The audience is visible in the background, adding to the lively atmosphere of what appears to be a talent competition. | [1152-1168s] In a brightly lit studio setting, three judges sit in red chairs on a stage with a large "V" backdrop, attentively watching a performance. The audience is seated in the darkened theater, their attention focused on the stage where a woman in a sparkly dress si
15. [reasoning] 问题：Who scored the first score?
   正确答案：Novak Djokovic
   视频 47 分钟；答案时段 658–676 秒（长 18 秒），距提问 36 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[640-656s] In a large stadium filled with spectators, a tennis player dressed in blue is seen walking across the court while holding a tennis racket and ball. The court is marked with "Melbourne" and surrounded by advertisements for brands like Kia and Emirates. As the player moves, he appears to be preparing for or concluding a match, with other individuals on the sidelines possibly being officials or ball boys. | [656-672s] In a large stadium filled with spectators, two tennis players are engaged in a match on a blue court. The player in the blue shirt is seen preparing to serve, while the player in the white shirt and headband gets ready to receive. The crowd watches intently as the playe
16. [event understanding] 问题：What is the score of Liverpool in the FA Cup at Anfield?
   正确答案：6:1
   视频 100 分钟；答案时段 12–22 秒（长 10 秒），距提问 100 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] In a football stadium filled with spectators, two teams are lined up on the field for a kickoff. The team in red jerseys is positioned to kick off, while the opposing team in blue and white jerseys waits in their respective positions. As the game begins, the player in red kicks the ball forward, initiating play. The scoreboard indicates that it is the first minute of the match, with both teams currently | [16-32s] In a football match between Bristol City and Liverpool, players from both teams are seen actively engaging in the game on a well-maintained field. The scoreboard indicates that it is the early stages of the match with no goals scored yet. As the action unfolds, a player fro
17. [key information retrieval] 问题：What number is highlighted with rectangle in the chart written with pencil in numerical increasing order for each name?
   正确答案：25
   视频 58 分钟；答案时段 2356–2365 秒（长 9 秒），距提问 18 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 1
   高清描述（答案时段 ±8 秒）：[2336-2352s] In the video, a group of men in military uniforms are seen inside a ship's control room, discussing their situation and planning a search operation. The scene then shifts to an exterior view of the ship at sea, where another vessel is spotted in the distance, prompting speculation about its intentions. | [2352-2368s] The video begins with a large cargo ship sailing on the ocean, followed by scenes of shirtless men in a room and a man on a boat using binoculars. The focus then shifts to a calendar with handwritten numbers and dates, accompanied by text expressing hope and the passage of time. Finally, a man is shown speaking in front of a window with curtains and a plant nearby. 
18. [summarization] 问题：What happens between the scores of 4-5 and 4-6 in the game?
   正确答案：Two unforced errors from Venus to start the 10th game. Serena closes in on the set. And another ace brings three set points. And Serena hits an ace
   视频 73 分钟；答案时段 1976–2116 秒（长 140 秒），距提问 38 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1952-1968s] In a large stadium filled with spectators, a tennis match is taking place on a blue court. The scoreboard indicates that it is the Women's Singles Championship between Venus Williams and Serena Williams, with Serena leading 5-3. Serena, dressed in a black and white outfit, is seen celebrating after hitting a powerful serve at 176 km/h, as displayed on the screen behind her. | [1968-1984s] In a tennis match at the Australian Open in Melbourne, Venus Williams and Serena Williams are competing against each other. The scoreboard shows Venus Williams with 3 points and Serena Williams with 5 points. The players are seen serving and returning shots on the blue court, with the audience 
19. [entity recognition] 问题：What color watch do respondents wearing blue short sleeves and glasses wear?
   正确答案：Black
   视频 44 分钟；答案时段 1800–1810 秒（长 10 秒），距提问 14 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1776-1792s] The video begins with an aerial view of a forest fire, showing thick smoke billowing from the trees. It then transitions to a cityscape shrouded in fog, featuring modern buildings and a waterfront area. The scene shifts to two women walking outdoors, both wearing face masks, followed by a woman helping a young boy put on his mask. Finally, the video shows a close-up of a young | [1792-1808s] In a laboratory setting, a man in a blue shirt is seen holding and examining a white mask with orange straps. The scene includes close-up shots of the mask displayed on mannequin heads, highlighting its design and features. The environment suggests a focus on product demonstration or quality
20. [temporal grounding] 问题：What factor does not make the fight from 13:08-16:06 difficult?
   正确答案：The traps below the ground
   视频 34 分钟；答案时段 788–966 秒（长 178 秒），距提问 18 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 1，答案条目放大 1
   高清描述（答案时段 ±8 秒）：[768-784s] In a dimly lit, monochromatic setting, a character dressed in dark clothing is seen engaging in a dramatic fall from a high place. The individual lands on a stone surface, appearing to be in distress as they struggle to get up. The environment suggests an ancient or historical location with stone architecture and minimal lighting, enhancing the somber mood of the scene. | [784-800s] In a dimly lit, atmospheric setting resembling an ancient temple or fortress, a man in traditional attire is seen lying on the ground before suddenly rising to his feet. He appears to be preparing for combat as he faces off against a group of armored warriors who are advancing towards him with swords d
21. [event understanding] 问题：What happens in the vampire's dream after he faints in front of the girl?
   正确答案：The girl ties him to a tree and burns him
   视频 82 分钟；答案时段 870–900 秒（长 30 秒），距提问 67 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[848-864s] In a classroom setting, a boy with spiky hair and a red face is seen sitting at a desk, looking angry as he holds a pink phone. A girl with short black hair approaches him, appearing concerned, and they engage in a heated argument over the phone. The scene captures their intense expressions and gestures, highlighting the conflict between them. | [864-880s] In a classroom setting, a young girl with short black hair and a red hair clip is seen interacting with a pink phone. She appears to be showing the phone to another character, who has a vampire-like appearance with pointed ears and fangs. The vampire character seems agitated or angry as they engage in what looks like a confronta
22. [key information retrieval] 问题：What color is the sky in the last song?
   正确答案：Black
   视频 60 分钟；答案时段 3479–3550 秒（长 71 秒），距提问 1 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[3456-3472s] In a dimly lit alleyway, a man in a black suit and a woman with long blonde hair are seen walking towards the camera. The man is holding a cigarette and appears to be singing or speaking passionately, while the woman looks on with a serious expression. The setting is dark and moody, with blue lighting illuminating the scene, creating an intense and dramatic atmosphere. | [3472-3488s] In a dimly lit, futuristic setting with blue neon lights, a man wearing a black hat and an ornate jacket adorned with gold embellishments sings passionately while gesturing expressively. The scene transitions to show a woman with long blonde hair standing in a similarly atmospheric environment, foll
23. [entity recognition] 问题：Who is the man wearing glasses, a black suit, and a blue patterned tie?
   正确答案：Li Kaifu
   视频 114 分钟；答案时段 797–797 秒（长 0 秒），距提问 101 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[784-800s] A man in a suit is seen speaking in front of a wall with various logos and text, including "Driving & Robots" and "OURS." The scene then transitions to a white car driving on a road, followed by another shot of the same man continuing his speech. | [800-816s] In a well-lit room, a man in a suit stands in front of a wall adorned with various logos and text, including "Driving & Robots" and "OURS." He appears to be giving a presentation or speech. The scene transitions to another setting where a different man, dressed casually in a hoodie, is addressing an audience seated in rows. Behind him, a screen displays the text "How
24. [temporal grounding] 问题：How many news events were told during this time 24:04-27:10?
   正确答案：5
   视频 85 分钟；答案时段 1504–1630 秒（长 126 秒），距提问 57 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 无，只给问题 0，答案条目放大 1
   高清描述（答案时段 ±8 秒）：[1488-1504s] The video begins with a scene from a TV show set, featuring a blue-lit stage with people walking around and a large screen displaying "COMING UP" and "THE ORIGINAL." The scene transitions to an outdoor shot of a building with a sign reading "P&G," followed by a close-up of a computer screen showing the Procter & Gamble logo. The text "TIDE POD | [1504-1520s] In a desert setting, several individuals are seen working together to fold and pack a large hot air balloon. The scene includes two pickup trucks parked nearby, with one truck having its tailgate open, possibly for loading equipment. A text overlay indicates that this footage is related to an error found in the autopsy repor
25. [event understanding] 问题：Why is the referee clapping at 37:39 in the video?
   正确答案：Signaling the start of the match
   视频 46 分钟；答案时段 2259–2259 秒（长 0 秒），距提问 8 分钟
   对错：现方法 0，全存 0，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2240-2256s] In a dimly lit arena, two men are seen inside an octagonal cage, likely preparing for a mixed martial arts fight. One man is wearing a white robe with "Jiu Jitsu" written on it, while the other is shirtless and appears to be getting ready for the match. The atmosphere is tense as they stand near each other, possibly exchanging words or strategies. In the background | [2256-2272s] In a mixed martial arts (MMA) ring, two fighters face off under the watchful eyes of a referee and an audience. One fighter is dressed in black shorts while the other wears a white gi with a black belt, indicating their respective styles of combat. The scene captures the tension and anticipation as they

## 2b：全存答错、只给答案片段也答错（在这个画质下做不到）（229 题）
- 题型：{'event understanding': 84, 'entity recognition': 71, 'reasoning': 31, 'summarization': 16, 'key information retrieval': 15, 'temporal grounding': 12}
- 答案时段长度中位 24 秒（>120 秒的占 0.29）；距提问中位 33 分钟；视频长度中位 69 分钟
- 只给答案片段时把 1 fps 320×240 换成 2 fps 448×336：33/163 题答对（20%）
- 高清 16 秒描述（1152×640）在答案时段里写出正确选项的词：8%（错误选项的平均匹配率 7%，作对照）；有描述的题 229

### 案例（不列选项，只列正确答案）
1. [temporal grounding] 问题：How many policemen are riding cars from 10:05-10:07?
   正确答案：6
   视频 74 分钟；答案时段 605–607 秒（长 2 秒），距提问 64 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[592-608s] In a vibrant animated scene, a group of anthropomorphic cats dressed in police uniforms are riding motorcycles through a lush green landscape. The lead cat, wearing a distinctive black and white uniform with a red cap, appears to be directing the others as they navigate along a winding dirt path surrounded by tall grass and trees under a clear blue sky. | [608-624s] In a cartoon setting, a group of anthropomorphic cats dressed in racing gear are seen riding motorcycles across a hilly landscape. The lead cat, wearing a black and white outfit with a red scarf, appears to be shouting or cheering as they navigate the terrain. Behind them, other cats in blue and white outfits follow cl
2. [reasoning] 问题：How many laps does a game take?
   正确答案：25
   视频 40 分钟；答案时段 342–388 秒（长 46 秒），距提问 33 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[320-336s] In a large stadium filled with spectators, a group of athletes is seen running on a track during what appears to be a competitive event. The runners are spread across multiple lanes, and the crowd watches intently as they progress along the curved path. Visible in the background are Olympic rings and banners indicating that this is part of the London 2012 Olympics. | [336-352s] A group of athletes are running on a track in an outdoor stadium filled with spectators. The runners, wearing various colored uniforms, are spread out across the lanes as they compete in what appears to be a long-distance race. The camera captures both close-up shots of individual runners and wider angles s
3. [event understanding] 问题：What happened on the stage after the royal family left?
   正确答案：Shake hands with the winners
   视频 95 分钟；答案时段 4852–5040 秒（长 188 秒），距提问 11 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[4832-4848s] In a warmly lit concert hall, an orchestra is performing with musicians dressed in formal attire playing various instruments such as violins, cellos, and flutes. A conductor, wearing a black dress, energetically leads the ensemble while another individual with long gray hair stands nearby, possibly assisting or observing. The setting includes music stands, microphones, and decorative elements like flowers, creating an elegant atmosphere for | [4848-4864s] In a grand hall adorned with an orchestra and a large audience, a formal event is taking place on a stage decorated with blue carpeting and floral arrangements. A group of formally dressed individuals, including men in suits an
4. [summarization] 问题：What is the content of the entire video about?
   正确答案：This video narrates the entire process of the 2016 men's volleyball final, in which the Brazilian team defeated Italy 3-0 to win the championship
   视频 118 分钟；答案时段 0–7108 秒（长 7108 秒），距提问 0 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] In a vibrant indoor sports arena, a group of enthusiastic spectators cheer on their team, waving flags and capturing the moment with their phones. The scene transitions to a volleyball court where players in blue uniforms gather for a pre-game huddle, displaying numbers such as 14 and 4 on their jerseys. As they prepare to take their positions, the atmosphere is charged with anticipation, highlighted by the presence | [16-32s] In a vibrant indoor volleyball arena, the Italian team is seen celebrating on the court. The players, wearing blue jerseys with numbers and names displayed on an overlay, are high-fiving and cheering enthusiastically. The starting lineup for Italy is shown on t
5. [entity recognition] 问题：How many colors are there in the background of rainbow decoration on the stage?
   正确答案：Six colors
   视频 84 分钟；答案时段 230–231 秒（长 1 秒），距提问 80 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[208-224s] In a vibrant concert setting, Katy Perry performs on stage wearing a striking green and black outfit. She is accompanied by backup dancers dressed in red bodysuits with box-like headpieces, adding a unique visual element to the performance. The stage is adorned with colorful lighting and large screens displaying dynamic visuals, enhancing the energetic atmosphere of the show. | [224-240s] On a brightly lit stage, a woman in a green tiger-striped outfit sings into a microphone while surrounded by dancers wearing red bodysuits and carrying large boxes on their heads. The backdrop features a vibrant rainbow arch and dynamic visuals, including a giant hand and abstract shapes, enhanci
6. [key information retrieval] 问题：How many times do the two teams hit the ball after the game score is 2-1, point score is 0-30?
   正确答案：9
   视频 47 分钟；答案时段 570–600 秒（长 30 秒），距提问 37 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[560-576s] In a tennis match held in Perth, a player in a red outfit serves the ball to her opponent dressed in black. The scoreboard indicates that Williams/Tiafoe are leading with a score of 2-0 against Bencic/Federer, who have 15 points. As the rally progresses, the players exhibit intense focus and athleticism, showcasing their skills on the court. | [576-592s] In a tennis match held in Perth, as indicated by the signage, players from two teams are engaged in an intense game. The scoreboard shows "Williams / Tiafoe" leading with a score of 2-0 against "Bencic / Federer," who have a score of 1-30. The court is marked with various sponsor logos such as "Emirates," " | [592-608s] In a tenni
7. [temporal grounding] 问题：Who gets the ball and saves Brighton at 78:07?
   正确答案：Robertson
   视频 100 分钟；答案时段 4687–4700 秒（长 13 秒），距提问 22 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[4672-4688s] In a football match between Bristol City and Liverpool, the game is tied at 1-1 with 75 minutes and 10 seconds elapsed. Players from both teams are actively engaged in the play, maneuvering the ball across the field as they attempt to gain an advantage. The scene captures the intensity of the match, with players strategically positioning themselves to either defend or attack. | [4688-4704s] In a football match between Brighton and Hove Albion (BRI) and Liverpool (LIV), the scoreboard shows a 1-1 tie at the 75th minute. The goalkeeper, wearing a black jersey with "American Express" written on it, is seen diving to save a shot from an opposing player in a red jersey. After making 
8. [reasoning] 问题：Why does Lee Chong Wei lose the the most points for the first game?
   正确答案：Beat the shuttlecock out of bounds
   视频 96 分钟；答案时段 513–1947 秒（长 1434 秒），距提问 63 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[496-512s] In a large indoor arena, two badminton players are seen on opposite sides of the court, preparing for a match. The player in red is positioned on the left side of the court, while the player in blue stands on the right. Both players hold their rackets and appear focused, with the scoreboard showing "0-0" indicating the start of the game. The audience in the background | [512-528s] In a vibrant indoor badminton court during the Rio 2016 Olympics, two players are engaged in an intense match. The player in red, identified as Lin Dan from China, is seen actively moving around the court, while his opponent, Chong Wei Lee from Malaysia, dressed in blue, prepares to return the shuttlecoc
9. [event understanding] 问题：What does the man in the green hat and coat do when the background shows 126km/h?
   正确答案：Helping pick up balls
   视频 73 分钟；答案时段 1182–1182 秒（长 0 秒），距提问 53 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1168-1184s] In a professional tennis match at the Australian Open in Melbourne, Venus Williams serves to her sister Serena Williams during a crucial point. The scoreboard shows that both players are tied at 40-40, with Serena serving for the match. After a brief rally, Serena wins the point, taking the lead in the game. | [1184-1200s] In a tennis match at the Melbourne venue, Venus Williams and Serena Williams are competing against each other. The scoreboard shows that Venus Williams is serving with an advantage, while Serena Williams is on break point. The audience watches intently as the players prepare for the next serve.
10. [summarization] 问题：What happens in the first set?
   正确答案：The two teams take turns to score to tiebreak, and the Swiss team finally win the game
   视频 47 分钟；答案时段 1010–2545 秒（长 1535 秒），距提问 4 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[992-1008s] The video shows a scoreboard from a tennis match between Williams/Tiafoe and Bencic/Federer, displaying statistics such as first serve percentage, aces, double faults, winners, unforced errors, break points won, second serve points won, and total points won. The scoreboard is set against a backdrop featuring flags, indicating an international setting, likely during the Hopman Cup event. | [1008-1024s] In a tennis match held in Perth, four players are engaged in an intense game on a blue court. The players, dressed in athletic attire, skillfully maneuver around the court, hitting the ball back and forth over the net. Spectators fill the stands, watching the action unfold, while pr
11. [entity recognition] 问题：How many flowers does the vlogger draw?
   正确答案：Nineteen
   视频 36 分钟；答案时段 1225–1350 秒（长 125 秒），距提问 13 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1216-1232s] In a well-lit room, a person is seen preparing to create wax seals on a white table. Various objects are present, including small bottles of colored wax, a lit candle in a glass holder, and a decorative mug with a blue handle. The individual uses a dropper to place drops of different colored waxes onto the table, while a piece of paper with floral designs lies nearby. A | [1232-1248s] A person is seen painting on a piece of paper with a blue pen, surrounded by various bottles of paint and a lit candle. The individual continues to paint on the paper while occasionally dipping the pen into the paint bottles. | [1248-1264s] In a well-lit room, a person is seen painting flowers on a
12. [key information retrieval] 问题：What is Federer's average forehand topspin speed when the game score is 1-1, and point score is 30-0? 
   正确答案：119 KM/H
   视频 47 分钟；答案时段 405–410 秒（长 5 秒），距提问 40 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[384-400s] In a tennis match held in Perth, two teams are competing on a blue court. The scoreboard shows that Williams/Tiafoe is leading with a score of 15 to 0 against Bencic/Federer. A female player in a pink outfit serves the ball, initiating an exchange with her opponents. The setting includes various advertisements and branding around the court, indicating a professional tournament environment | [400-416s] In a tennis match, two players are seen on the court, one dressed in red and the other in pink, both holding their rackets. The player in red walks across the court while the player in pink stands still. In another scene, a man wearing a blue shirt and headband is shown adjusting his
13. [temporal grounding] 问题：When does the prince and the mermaid meet face to face for the first time?
   正确答案：70:43
   视频 126 分钟；答案时段 4240–4245 秒（长 5 秒），距提问 55 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[4224-4240s] In a dimly lit theater, a group of performers dressed in elaborate costumes with large feathered hats are engaged in a choreographed dance routine on stage. The backdrop features a painted scene resembling a cave or rocky landscape, illuminated by dramatic blue lighting that enhances the theatrical atmosphere. As the performance progresses, the dancers move energetically across the stage, their synchronized movements creating a visually captivating display. | [4240-4256s] In a theatrical setting, a man dressed in a white shirt and blue pants with a red sash walks across the stage towards a woman sitting on the ground. The woman, wearing a green dress, has her hands covering her 
14. [reasoning] 问题：Why is Tiafoe so happy when the game score is 1-1, point score is 40-0?
   正确答案：They score consecutively without losing a point
   视频 47 分钟；答案时段 435–445 秒（长 10 秒），距提问 39 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[416-432s] In a tennis match at the Perth tournament, players are seen competing on a blue court with visible branding from sponsors like Mastercard and Jaguar. The scoreboard indicates that Williams/Tiafoe are leading against Bencic/Federer with a score of 30-0 in the current game. Players are actively engaged in the game, moving strategically across the court while spectators watch from the stands. | [432-448s] In a tennis match held in Perth, the scoreboard shows Williams/Tiafoe leading against Bencic/Federer with a score of 40-0. The players are seen celebrating on the court after winning a point, while Federer appears visibly disappointed. The setting is an indoor stadium with advertise
15. [event understanding] 问题：What happens that makes the flowers in the pot die?
   正确答案：A storm comes to the town and so does the queen. The temperature decreases drastically
   视频 71 分钟；答案时段 674–689 秒（长 15 秒），距提问 59 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[656-672s] In a snowy, icy landscape, a character is seen riding a motorcycle at high speed, navigating through the challenging terrain. The scene then transitions to an indoor setting where an elderly woman sits in a chair, knitting, while two children sit nearby, attentively watching her. | [672-688s] In a warmly lit room with red walls adorned with crosses, two children—a girl in a blue top and orange skirt, and a boy in a brown jacket—are seated on a bench. They run towards a window as snow begins to fall outside, where they watch a figure dressed in white, possibly an angel or snow spirit, gracefully flying through the snowy night sky. The scene captures their wonder and excitement | [6
16. [summarization] 问题：What is the highlight of the first inning in the video?
   正确答案：With a powerful serve, Venus scores, but Serena responds strongly with skillful shots, securing a break point and ultimately taking a 1-0 lead in the match
   视频 73 分钟；答案时段 71–157 秒（长 86 秒），距提问 70 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[48-64s] In a tennis match at the Australian Open, Sloane Williams is seen preparing to serve on a blue court with "Melbourne" written on it. The scoreboard shows her leading against Venus Williams with a score of 15-0. Spectators fill the stands as Sloane bounces the ball and readies herself for the serve. | [64-80s] In a tennis match, Venus Williams serves the ball to her sister Serena Williams on a blue court. The scoreboard shows Venus at 0 and Serena at 15, indicating the current score of the game. | [80-96s] In a tennis match at the Melbourne venue, Venus Williams serves the ball to her sister Serena Williams, who is positioned on the opposite side of the court. The scoreboard indicate
17. [entity recognition] 问题：Which speaker remains standing on the stage?
   正确答案：The second one
   视频 98 分钟；答案时段 0–5867 秒（长 5867 秒），距提问 0 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] The video shows a large audience seated in a dimly lit auditorium, facing a stage with a prominent screen displaying "Intel Vision" and "Forward Looking Statements." The screen contains detailed text outlining various business plans, strategies, and potential risks associated with Intel's future technologies and operations. The setting suggests a formal presentation or conference environment where attendees are likely listening to a speech or presentation related to Intel's | [16-32s] The video clip features a static slide with a dark blue background and white text, presenting a section titled "Forward Looking Statements." The slide contains detailed paragraphs of text discussing var
18. [key information retrieval] 问题：Who declares him as the State's political leader in the news related to River Politics?
   正确答案：Jimh Ibrahim
   视频 61 分钟；答案时段 394–752 秒（长 358 秒），距提问 49 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[384-400s] The video features a news broadcast from Channels TV, focusing on Rivers politics. The anchor, dressed in a suit and tie, delivers the news against a backdrop of a city skyline at night. The segment transitions to footage of a formal gathering where individuals are seated in ornate chairs, suggesting an event of significance. The attendees are dressed in traditional attire, indicating cultural or ceremonial importance. On-screen text highlights | [400-416s] The video captures a formal gathering in Rivers, Nigeria, where political figures are seated on ornate chairs, engaging in discussions. The attendees, dressed in traditional attire with vibrant colors and patterns, reflect the 
19. [temporal grounding] 问题：How was the point won at 15:04 and had a slow motion replay from 15:10-15:14?
   正确答案：A backhand topspin
   视频 80 分钟；答案时段 904–904 秒（长 0 秒），距提问 65 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[880-896s] In a table tennis match at the Tokyo 2020 Olympics, two players are seen preparing for a game. The player in the black shirt with purple accents is adjusting his paddle while standing near the net, and the other player, dressed in blue, is also getting ready on the opposite side of the table. The setting includes a red court with "Tokyo 2020" | [896-912s] In a table tennis match at the Tokyo 2020 Olympics, two players from China, Fan Zhendong and Ma Long, are seen competing on a vibrant red court. The scene captures an intense rally where both athletes display agility and skill, with close-up shots highlighting their focused expressions and dynamic movements. | [912-928s] In a tab
20. [reasoning] 问题：What might a passenger think about the vlogger from a third person perspective?
   正确答案：Normal. Because he talks to his phone
   视频 38 分钟；答案时段 0–2254 秒（长 2254 秒），距提问 0 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] In a bathroom setting, a man with dreadlocks is seen engaging in his morning routine. He starts by washing his face at the sink, which has various toiletries like toothbrushes and skincare products neatly arranged on the counter. The scene transitions to him applying skincare products while looking into the mirror, showcasing a well-organized space with a shower visible in the background. Text overlays such as "V | [16-32s] In a bathroom with light blue walls, a man with dreadlocks and tattoos on his arms is seen standing in front of a large mirror. He is wearing a black t-shirt and appears to be speaking or explaining something while gesturing with his hands. Behind him, there is a 
21. [event understanding] 问题：What is the talent show format of this show?
   正确答案：Contestants perform on stage and can advance if their performance impresses the judges
   视频 73 分钟；答案时段 0–4388 秒（长 4388 秒），距提问 0 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] In a brightly lit stage setting, four judges are seated at a long table with microphones and branded cups in front of them. The audience is visibly excited as one judge, dressed in a bright yellow outfit, stands up and moves energetically towards the stage. On stage, a performer dressed in an elaborate costume resembling an insect or arachnid engages in a dynamic dance routine, captivating the judges and | [16-32s] In a vibrant setting with a large star backdrop and the "America's Got Talent" logo, a performer executes an impressive pole dance routine on stage. The audience and judges, including recognizable figures like Simon Cowell, watch intently as the dancer showcases their skil
22. [summarization] 问题：How was news of the 'Dosumu fire disaster' be reported in the video?
   正确答案：First, the news was introduced by the host in the studio with a picture of the news in the background and then the picture was enlarged with tittle at the bottom. Then the scene played the video of the news with people interviewed in the video
   视频 61 分钟；答案时段 0–3601 秒（长 3601 秒），距提问 1 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] The video begins with a close-up of the word "NELS" in bold red letters, followed by an orange banner displaying various weather icons such as clouds, lightning, and sun. The scene transitions to a blue square featuring a white circle with a silhouette of the African continent, accompanied by the text "CHANNELS" below it. This logo is set against a backdrop resembling a map, emphasizing the | [16-32s] The video begins with a close-up of the "CHANNELS" logo, featuring a blue and white design with an African continent silhouette. The scene transitions to a nighttime view of a building illuminated by lights, displaying the same "CHANNELS" logo prominently on its facade. The camera then 
23. [entity recognition] 问题：How many tiers of seats are there behind the rostrum?
   正确答案：5
   视频 84 分钟；答案时段 696–702 秒（长 6 秒），距提问 73 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[672-688s] In a grand hall filled with an audience, a formal event is taking place, likely the Nobel Prize ceremony. A man in a tuxedo stands at a podium adorned with a microphone and a medal, delivering a speech. Behind him, a statue of a bearded man is prominently displayed against a backdrop of lush greenery. The stage is decorated with blue lighting and floral arrangements, while rows of | [688-704s] In a formal setting, an older man in a suit and bow tie stands at a podium adorned with a gold emblem, delivering a speech. Behind him, a large audience dressed in formal attire is seated on red chairs, attentively listening to his address. The stage is decorated with vibrant flowers and fea
24. [key information retrieval] 问题：Which team was leading before the eighteenth point in the second set?
   正确答案：Italy
   视频 118 分钟；答案时段 1940–2480 秒（长 540 秒），距提问 77 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1920-1936s] In a volleyball match at the Rio 2016 Olympics, players from Italy and Brazil are seen on the court. The scoreboard shows Brazil leading with one set to zero against Italy. A player from Italy, wearing jersey number five, is highlighted with his stats displayed, indicating he has made six spikes out of eight attempts. The scene captures the intensity of the game as players prepare for the next | [1936-1952s] In a vibrant indoor volleyball court, two teams are engaged in an intense match during the Rio 2016 Olympics. The Italian team, dressed in blue, competes against the Brazilian team, wearing yellow and blue uniforms. As the game progresses, players from both teams exhibit dyn
25. [temporal grounding] 问题：When does the first game start?
   正确答案：05:15
   视频 40 分钟；答案时段 314–316 秒（长 2 秒），距提问 35 分钟
   对错：现方法 0，全存 0，只给片段 1fps 0，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[304-320s] In a stadium filled with spectators, a group of athletes is preparing for a race on a track. The runners, wearing bibs with names like "BEKELE" and "MASAI," are seen getting into position as the race begins. As they start running, the camera captures their movement around the track, highlighting the competitive atmosphere of the event. | [320-336s] In a large stadium filled with spectators, a group of athletes is seen running on a track during what appears to be a competitive event. The runners are spread across multiple lanes, and the crowd watches intently as they progress along the curved path. Visible in the background are Olympic rings and banners indicating that this is part

## 1c：全存答对、现方法存了答案时段的条目但放大也答不对（83 题）
- 题型：{'event understanding': 38, 'entity recognition': 19, 'reasoning': 11, 'key information retrieval': 7, 'temporal grounding': 5, 'summarization': 3}
- 答案时段长度中位 20 秒（>120 秒的占 0.20）；距提问中位 38 分钟；视频长度中位 71 分钟
- 只给答案片段时把 1 fps 320×240 换成 2 fps 448×336：31/47 题答对（66%）
- 高清 16 秒描述（1152×640）在答案时段里写出正确选项的词：15%（错误选项的平均匹配率 4%，作对照）；有描述的题 82

### 案例（不列选项，只列正确答案）
1. [event understanding] 问题：At 32:20 in the video, what method is the man in white starting to use to strike the opponent?
   正确答案：He starts using both hands to strike the opponent's head
   视频 46 分钟；答案时段 1940–1970 秒（长 30 秒），距提问 13 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1920-1936s] In a UFC match, two fighters are engaged in a grappling exchange on the mat. The fighter in black shorts is attempting to secure a dominant position over his opponent, who is wearing white shorts. As they struggle for control, the camera captures their intense effort through the chain-link fence of the octagon. The scene highlights the physicality and strategy involved in mixed martial arts combat. | [1936-1952s] In a UFC match, two fighters are engaged in a grappling exchange on the mat within an octagonal cage. The fighter in white shorts is attempting to secure a submission hold on his opponent, who is wearing black shorts. A referee closely monitors the action, ensuring the 
2. [entity recognition] 问题：What's the panda's hand?
   正确答案：Tape recorder and shovel
   视频 74 分钟；答案时段 1143–1145 秒（长 2 秒），距提问 55 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1120-1136s] In a vibrant animated scene, a rabbit drives a red tractor pulling a trailer filled with rocks across a lush green landscape dotted with trees and houses. Meanwhile, a monkey in a brown outfit is seen hiding behind a large leaf, peeking out curiously at the surroundings. The setting appears to be a peaceful countryside where various animals are engaged in different activities, contributing to a lively and colorful environment. | [1136-1152s] In a vibrant animated scene, a panda character is seen holding a shovel and a boombox while interacting with other anthropomorphic animal characters in a lush green environment. The setting includes a small house with a red roof, surrounded 
3. [summarization] 问题：What does the vlogger do after he tries a traditional hat and before he visits the white and red building?
   正确答案：He visits the zoo, walks in the forest, visits a local market and talks to a boy in green shirt in the market
   视频 116 分钟；答案时段 1529–2156 秒（长 627 秒），距提问 81 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1520-1536s] In the video, a man and a woman are seen walking through a lush forested area. The man is wearing a hat and a plaid shirt, while the woman has long black hair. They appear to be exploring the natural surroundings, which include tall trees and greenery. As they walk, they pass by a small building with a red door, possibly a local structure or entrance to an attraction | [1536-1552s] In a lush, green outdoor setting, a man and a woman are seen engaging in conversation while standing near a road. The woman, dressed in traditional attire with an elaborate hairstyle, is adjusting her hair as they talk. The scene transitions to show a large animal, possibly a yak, walking on rocky ter
4. [reasoning] 问题：What might be the most likely reason the vlogger doesn't enter the national monument on the first day?
   正确答案：Because it's closed on Monday
   视频 57 分钟；答案时段 1140–1200 秒（长 60 秒），距提问 37 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1120-1136s] The video begins with a view of a city street, showcasing a row of concrete barriers and a green truck parked on the side. The scene transitions to a park area where several motorcycles are parked behind barbed wire fencing. As the camera pans around, it captures the lush greenery and trees within the park. Finally, the video shows a woman standing in front of the park, pointing towards the camera | [1136-1152s] A man with red hair, wearing a black shirt with floral patterns and carrying a backpack, is seen walking on a sidewalk while talking to the camera. He gestures with his right hand as he speaks. The background features lush greenery, including trees and bushes, along with
5. [key information retrieval] 问题：What color clothes is the fifth speaker wearing in the video?
   正确答案：Black
   视频 98 分钟；答案时段 2951–2960 秒（长 9 秒），距提问 48 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2928-2944s] A man in a suit and glasses is giving a speech on stage, using hand gestures to emphasize his points. The background features a blue screen with some graphical elements, suggesting a formal presentation or conference setting. | [2944-2960s] In a conference setting, two men are on stage with a blue background featuring pixelated patterns. The man on the right, dressed in a black suit and glasses, is actively speaking and gesturing with his hands, while the man on the left, wearing a brown jacket and jeans, listens attentively. The audience is visible in the foreground, indicating that this is a formal presentation or discussion. | [2960-2976s] In a well-lit conference room with a
6. [temporal grounding] 问题：Where does this scene at 14:45 take place?
   正确答案：In the audience seats
   视频 34 分钟；答案时段 885–886 秒（长 1 秒），距提问 19 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[864-880s] In a brightly lit stage setting, four judges sit at a long table with microphones and Sonic-branded cups in front of them. The audience is visibly engaged, clapping and smiling as they watch the performance. A woman dressed in a stylish outfit confidently walks onto the stage, carrying a handbag, while the judges react with amusement and anticipation. | [880-896s] In a brightly lit stage setting, a woman dressed in a leopard print coat and black outfit with a large white necklace is performing on "America's Got Talent." She energetically dances and gestures to an enthusiastic audience, who are clapping and cheering. The judges, seated at a desk marked with the show's logo, watch h
7. [event understanding] 问题：What is the video time interval that the vlogger visit the cultural center?
   正确答案：10:35-14:15
   视频 116 分钟；答案时段 635–855 秒（长 220 秒），距提问 102 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[624-640s] A couple is seen walking hand in hand across a grassy field with mountains in the background. The scene transitions to an indoor setting where a man and woman are standing in front of a stone wall adorned with various objects, including wooden barrels and traditional attire. The video then shifts to an aerial view of a mountainous landscape, showcasing a valley with a town nestled between the hills. | [640-656s] In a rustic room adorned with traditional tools and artifacts, a woman dressed in vibrant traditional attire stands and speaks to the camera. She is surrounded by various cultural items, including a shield and baskets, while text prompts viewers to engage with the content.
8. [entity recognition] 问题：Who is the Best Supporting Actor?
   正确答案：Robert Downey Jr
   视频 86 分钟；答案时段 2469–2926 秒（长 457 秒），距提问 38 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2448-2464s] In a formal setting, Jimmy Kimmel, dressed in a black tuxedo with a bow tie, stands on stage against a blue backdrop. He gestures expressively with his hands while speaking, indicating he is likely delivering a speech or hosting an event. The atmosphere suggests a formal occasion, possibly an awards ceremony or special program. | [2464-2480s] In a formal setting, a man in a tuxedo stands on stage addressing an audience at what appears to be an awards ceremony. The backdrop features elegant blue drapes and a large screen displaying the text "SUPPORTING ACTOR" along with images of individuals holding trophies, suggesting that the event is recognizing achievements in acting. | [248
9. [summarization] 问题：What happens from 02:03-04:09?
   正确答案：The two people pick beech nut, play with the dog
   视频 61 分钟；答案时段 123–249 秒（长 126 秒），距提问 57 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[112-128s] In a forest setting covered with fallen leaves, two individuals and a dog are seen walking through the woods. The person in front is carrying a shovel over their shoulder, while the other individual follows closely behind. The dog runs ahead of them, exploring the leaf-strewn ground. As they continue their journey, the camera captures their movement from various angles, highlighting the serene and natural environment around them. | [128-144s] In a forest setting covered with brown leaves, two individuals are seen collecting beech nuts. One person, wearing a blue headscarf and an orange vest, bends down to pick up the nuts from the ground and places them into a metal bucket held by
10. [reasoning] 问题：Why are the audience cheering when the score is 61-56?
   正确答案：Australia No. 6 scores a three-pointer
   视频 120 分钟；答案时段 4740–4760 秒（长 20 秒），距提问 40 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[4720-4736s] In a basketball game between the USA and Australia, players from both teams are seen on the court during the third quarter with 7:30 remaining. The scoreboard shows the USA leading with a score of 59 to Australia's 53. Players in green jerseys representing Australia and white jerseys representing the USA are actively engaged in the game, moving around the court as they compete. | [4736-4752s] In a basketball game between the USA and Australia, players from both teams are seen running on the court. The scoreboard shows that it is the third quarter with 7:26 remaining, and the USA leading with a score of 61 to Australia's 53. The players are wearing white and green uniforms respec
11. [key information retrieval] 问题：What does the chef write when he first writing on paper?
   正确答案：Burger Branding
   视频 42 分钟；答案时段 232–242 秒（长 10 秒），距提问 38 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[208-224s] In a bustling kitchen, chefs in white uniforms are actively preparing food. One chef is seen stirring a pan on the stove while another handles ingredients nearby. The environment is filled with various cooking utensils and equipment, indicating a busy and professional culinary setting. | [224-240s] In a bustling restaurant kitchen, chefs are seen preparing food on a stainless steel counter. The scene includes various cooking utensils and ingredients, with one chef writing on a piece of paper while another handles a plate of food. The environment is lively, with multiple chefs working efficiently in the background. | [240-256s] In a bustling restaurant, a person is seen holding a p
12. [temporal grounding] 问题：Who falls in the restricted area at 65:42?
   正确答案：Konaté
   视频 100 分钟；答案时段 3942–3969 秒（长 27 秒），距提问 34 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 1，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[3920-3936s] In a football match between Brighton and Liverpool, the scene captures players from both teams on the field. The scoreboard indicates that it is the 62nd minute of the game, with both teams tied at one goal each. Players in blue and white jerseys are seen interacting, while those in red jerseys prepare for a free kick near the goal area. The stadium is filled with spectators, and advertisements for | [3936-3952s] In a football match between Brighton and Liverpool, players from both teams are seen on the field. The scoreboard shows that the game is tied at 1-1 with 62 minutes and 54 seconds elapsed. Players in red jerseys (Liverpool) and blue jerseys (Brighton) are positioned nea
13. [event understanding] 问题：What does Thomas do before sleeping?
   正确答案：He goes to a party
   视频 35 分钟；答案时段 1618–1633 秒（长 15 秒），距提问 7 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1600-1616s] In a dimly lit urban setting at night, a group of young men are seen walking together on a street lined with parked cars and illuminated by streetlights. The scene transitions to an indoor location where the same group is now entering a building through a doorway. One of the men, wearing a black shirt with "WNX" printed on it, leads the way while another man in a white shirt | [1616-1632s] In a dimly lit room, three men are seen smiling and laughing together. The scene then transitions to an outdoor setting at night, where a large crowd is gathered under red lighting. A man with a beard and wearing a black shirt is prominently featured in the foreground, while others can be seen
14. [entity recognition] 问题：What is on the other side of the river when the girl rides on a boat in spring?
   正确答案：A beautiful palace
   视频 71 分钟；答案时段 1208–1213 秒（长 5 秒），距提问 51 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1184-1200s] A blonde girl in a red skirt and black top is seen rowing a boat on a river, with birds flying around her. She then rows the boat into a forested area, where she stops and looks around. | [1200-1216s] In a serene animated setting, a young girl with blonde hair is seen in a boat on a river, surrounded by lush greenery. She appears to be singing or speaking as she moves through the water, her arms outstretched at times. The scene transitions to show a grand house with a large gate and two guards standing at attention, suggesting a sense of formality or importance. The overall atmosphere | [1216-1232s] In a serene animated setting, a woman in a red dress and black hat is seen rowin
15. [summarization] 问题：What happens from 35:52-36:41?
   正确答案：The woman goes to meet the man, but she is stopped by other people
   视频 55 分钟；答案时段 2152–2201 秒（长 49 秒），距提问 18 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2128-2144s] A girl with short black hair, wearing an orange top and white pants, is seen holding a book while standing next to a tree. She then walks away from the tree towards a dark doorway in a building. The scene transitions to show her walking down a street at night, passing by illuminated advertisements and posters featuring various images and Japanese text. | [2144-2160s] In a dimly lit corridor, a woman in an orange top and gray pants walks while holding a book. She passes by a sign that reads "地上出口" (Ground Exit) with a digital display showing the number 51. The scene transitions to a close-up of her face as she continues walking down the hallway, which is lined with posters on the
16. [reasoning] 问题：What is the thing that happens from 12:37-16:52?
   正确答案：A nightmare
   视频 40 分钟；答案时段 757–1012 秒（长 255 秒），距提问 23 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 无，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[736-752s] In a dimly lit room, a man in a suit and tie sits at a desk, gesturing with his hands as he speaks. The scene transitions to an exterior shot of a house at night, followed by the same man sleeping peacefully in bed. | [752-768s] In a dimly lit bedroom, two men are engaged in a conversation. One man is lying in bed while the other sits beside him, both appearing to be in a serious discussion. The room has a cozy ambiance with soft lighting and minimal decor, including a lamp and some pillows on the bed. | [768-784s] In a dimly lit hotel room, three men are engaged in a conversation. One man is sitting on the bed while another sits beside him, and the third man is seated in a chair 
17. [key information retrieval] 问题：What is the most likely way the vlogger hold the phone?
   正确答案：By a selfie stick
   视频 44 分钟；答案时段 1140–1170 秒（长 30 秒），距提问 25 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1120-1136s] A man is seen drinking from a bottle of water while walking down a busy street at night. He passes by various shops and restaurants, including one that sells real ales and another that sells whiskies. The street is filled with people walking around and cars driving by. | [1136-1152s] A man is walking down a street at night, holding a bottle of water and talking to the camera. He passes by various shops and restaurants, with people walking around him. The street is illuminated by streetlights and signs, creating a lively atmosphere. | [1152-1168s] A man is walking down a busy street at night, holding a bottle of water. He is talking to the camera as he walks past various shops an
18. [temporal grounding] 问题：How to describe the feeling of Lee Chong Wei at 48:16?
   正确答案：He feels frustrated because he does not catch the shuttlecock from the opponent
   视频 96 分钟；答案时段 2880–2897 秒（长 17 秒），距提问 48 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2864-2880s] In a badminton match at the Rio 2016 Olympics, two players are seen competing on a green court with "Rio 2016" branding. The scoreboard indicates that Malaysia (MAS) is trailing China (CHN) with scores of 0-16 and 1-5 respectively. The audience in the background watches intently as the players engage in an | [2880-2896s] In a badminton match at the Rio 2016 Olympics, two players compete on a green court marked with white lines and the Olympic logo. The scoreboard shows Malaysia (MAS) trailing China (CHN) with scores of 0-16 and 1-5 respectively. One player in red is seen celebrating after scoring a point, while the other player in blue prepares for | [2896-2912s] In a badminton 
19. [event understanding] 问题：What is the Nobel Prize in Physics awarded after?
   正确答案：Nobel Prize in Chemistry
   视频 75 分钟；答案时段 1668–1781 秒（长 113 秒），距提问 45 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1648-1664s] In a formal setting, several men dressed in tuxedos are seated and standing, attentively listening to a speaker at a podium adorned with flowers and a bust. The scene is part of an event related to the Nobel Prize, as indicated by the visible text "#nobelprize" and "THE NOBEL PRIZE" on the screen. | [1664-1680s] In a grand hall adorned with flowers and blue drapes, formally dressed individuals gather for what appears to be an awards ceremony. The audience, seated in rows of red chairs, watches attentively as people on stage, including those in elegant gowns and tuxedos, engage in formal proceedings. A podium with a golden emblem stands prominently at the center, suggesting speec
20. [entity recognition] 问题：When Putin spoke for the first time in the video, how many microphones were on the stage?
   正确答案：2
   视频 53 分钟；答案时段 55–68 秒（长 13 秒），距提问 52 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[32-48s] In a grand, ornately decorated room with golden doors and polished floors, two men in formal attire are seen conversing closely. The scene transitions to show uniformed guards opening the doors as another man in a suit walks through, followed by others, while photographers capture the moment. The setting exudes an air of formality and importance, suggesting a significant event or meeting is taking place. | [48-64s] In a grand hall adorned with flags and ornate decorations, a formal gathering takes place where numerous individuals in suits and military uniforms are seen applauding. The scene transitions to a man delivering a speech at a podium, with subtitles indicating his words abo
21. [reasoning] 问题：Why does Spain get a free kick for the first time?
   正确答案：Boateng squares into the shoulder of Iniesta
   视频 98 分钟；答案时段 2580–2640 秒（长 60 秒），距提问 54 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 1，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[2560-2576s] In this video clip, we see a soccer match between Germany and Spain, with the score tied at 0-0 and the game clock showing around the 40th minute. The players are actively engaged in the game, moving across the field as they attempt to gain control of the ball. The setting is a well-maintained soccer stadium with visible advertisements on the sidelines, including brands like | [2576-2592s] In this video clip, a soccer match is taking place between Germany and Spain, as indicated by the scoreboard showing "GER 0-0 ESP" at the 41st minute. The players are actively engaged in the game on a well-maintained field, with one player from Spain making a significant play near the goal are
22. [key information retrieval] 问题：How much water does the vlogger put in the bowl in 24:37?
   正确答案：Near 100ml
   视频 36 分钟；答案时段 1477–1447 秒（长 -30 秒），距提问 11 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：无
23. [temporal grounding] 问题：What appears from 00:23-00:24?
   正确答案：Sakura
   视频 44 分钟；答案时段 23–24 秒（长 1 秒），距提问 44 分钟
   对错：现方法 0，全存 1，只给片段 1fps 1，2fps 高一点的画质 1，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[0-16s] The video begins with a scene of a park where people are walking and enjoying the outdoors, surrounded by tall buildings in the background. The setting then shifts to a bustling city street filled with crowds of people crossing the road, with numerous billboards and advertisements visible on the buildings. Next, the video transitions to a train traveling along a track, followed by a serene view of a snowy landscape with a road | [16-32s] The video begins with a daytime scene of a city street, where a white and blue bus is driving past modern buildings. The scene transitions to a bustling night market filled with bright neon signs and crowds of people walking around. Next, the video s
24. [event understanding] 问题：Where does the vlogger do after finish eating the sandwiches?
   正确答案：Enjoy the sun outside the house
   视频 38 分钟；答案时段 605–613 秒（长 8 秒），距提问 27 分钟
   对错：现方法 0，全存 1，只给片段 1fps 0，2fps 高一点的画质 0，只给问题 0，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[592-608s] A man with dreadlocks and tattoos is seen sitting in a car, talking to the camera. He then transitions to a kitchen setting where he unwraps a sandwich from a branded paper wrapper, revealing its contents. The video captures his actions as he prepares to eat the sandwich. | [608-624s] A man with dreadlocks is seen in a kitchen, holding a large sandwich wrapped in paper with red text. He then moves outside to a patio area where he sits down next to a woman who is also seated on a chair. The setting includes a house with sliding glass doors and an outdoor view of trees and a clear sky.
25. [entity recognition] 问题：How many pictures of food are on the menu at 17:49?
   正确答案：11
   视频 109 分钟；答案时段 1065–1075 秒（长 10 秒），距提问 91 分钟
   对错：现方法 0，全存 1，只给片段 1fps None，2fps 高一点的画质 无，只给问题 None，答案条目放大 0
   高清描述（答案时段 ±8 秒）：[1056-1072s] A man wearing a black shirt with "I travel for food" written on it is seen walking down a street and then entering a restaurant. Inside, he sits at a table with two other men, one of whom is holding a menu. The menu features various dishes with prices listed in Korean won (W), including items like "Kimchi stew with spam" and "soft tofu stew with seafood." | [1072-1088s] A man in a black shirt with "I travel for food" written on it is seen holding a menu and smiling at the camera inside a restaurant. The scene then shifts to show the bustling kitchen where staff members are preparing food, including scooping kimchi into bowls and adding various toppings like eggs and vegetables.
