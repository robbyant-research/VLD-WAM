"use strict";

(() => {
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const navigation = document.getElementById("navigation");
  const menu = document.querySelector(".menu-toggle");
  const closeMenu = () => {
    menu.setAttribute("aria-expanded", "false");
    navigation.classList.remove("is-open");
  };
  menu.addEventListener("click", () => {
    const open = menu.getAttribute("aria-expanded") !== "true";
    menu.setAttribute("aria-expanded", String(open));
    navigation.classList.toggle("is-open", open);
  });
  navigation.querySelectorAll("a").forEach(link => link.addEventListener("click", closeMenu));
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      closeMenu();
      menu.focus();
    }
  });
  document.addEventListener("click", event => {
    if (!event.target.closest(".nav-wrap")) closeMenu();
  });
  window.matchMedia("(min-width: 901px)").addEventListener("change", closeMenu);
  const compactAuthors = window.matchMedia("(max-width: 520px)");
  const authorDetails = document.querySelector(".author-details");
  authorDetails.open = !compactAuthors.matches;
  compactAuthors.addEventListener("change", event => { authorDetails.open = !event.matches; });

  const film = document.getElementById("overview-video");
  const vldFilm = document.getElementById("vld-video");
  let vldVisible = false;
  let vldHasAutoplayed = false;
  const chapterButtons = [...document.querySelectorAll("[data-seek]")];
  const allDemos = [...document.querySelectorAll(".demo-card video")];
  let filmRequest = 0;

  function startFilm(seconds) {
    const request = ++filmRequest;
    allDemos.forEach(video => video.pause());
    if (film.readyState >= 1) {
      film.currentTime = seconds;
    } else {
      film.addEventListener("loadedmetadata", () => {
        if (request === filmRequest) film.currentTime = seconds;
      }, {once: true});
    }
    // Keep playback tied to the user gesture for browser media permissions.
    film.play().catch(() => { /* Native video controls remain available. */ });
  }
  chapterButtons.forEach(button => {
    button.addEventListener("click", () => startFilm(Number(button.dataset.seek)));
  });
  film.addEventListener("play", () => { vldFilm.pause(); allDemos.forEach(video => video.pause()); });
  film.addEventListener("timeupdate", () => {
    let current = chapterButtons[0];
    chapterButtons.forEach(button => {
      if (Number(button.dataset.seek) <= film.currentTime) current = button;
      button.removeAttribute("aria-current");
    });
    current.setAttribute("aria-current", "true");
  });

  // Native videos stay usable without JavaScript. Only hidden groups are lazy.
  function loadVideo(video) {
    if (video.dataset.src) {
      video.src = video.dataset.src;
      delete video.dataset.src;
      video.load();
    }
  }
  let autoplay = !reducedMotion.matches && !navigator.connection?.saveData;
  const autoplayButton = document.getElementById("toggle-demos");
  const visibleVideos = new WeakSet();
  const benchmarkButtons = [...document.querySelectorAll("[data-benchmark]")];
  const galleries = [...document.querySelectorAll("[data-gallery]")];
  const contexts = {
    robocasa: "Humanoid manipulation · GR1 · DiT-L · 1000-demo training",
    robotwin: "Bimanual manipulation · DiT-L",
    libero: "Franka manipulation · Spatial, Goal, and Long suites · DiT-L",
    plus: "Robustness evaluation · Franka · DiT-L",
    simpler: "Visual matching · Google / WidowX Robot · DiT-L"
  };
  function syncVideo(video) {
    const hidden = video.closest("[data-gallery]")?.hidden;
    if (autoplay && !hidden && visibleVideos.has(video) && !document.hidden && film.paused && vldFilm.paused) {
      loadVideo(video);
      video.play().catch(() => { /* Native controls remain available. */ });
    } else {
      video.pause();
    }
  }
  function syncAutoplay() {
    autoplayButton.textContent = autoplay ? "Autoplay on" : "Autoplay off";
    autoplayButton.setAttribute("aria-pressed", String(autoplay));
    allDemos.forEach(syncVideo);
    syncVldAutoplay();
  }
  autoplayButton.addEventListener("click", () => {
    autoplay = !autoplay;
    syncAutoplay();
  });
  benchmarkButtons.forEach(button => button.addEventListener("click", () => {
    const name = button.dataset.benchmark;
    allDemos.forEach(video => video.pause());
    benchmarkButtons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    galleries.forEach(gallery => {
      gallery.hidden = gallery.dataset.gallery !== name;
      if (!gallery.hidden) gallery.querySelectorAll("video").forEach(loadVideo);
    });
    document.getElementById("gallery-context").textContent = contexts[name];
    allDemos.forEach(syncVideo);
  }));
  if ("IntersectionObserver" in window) {
    const demoObserver = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) visibleVideos.add(entry.target);
        else visibleVideos.delete(entry.target);
        syncVideo(entry.target);
      });
    }, {threshold: 0.35});
    allDemos.forEach(video => demoObserver.observe(video));
    const passiveMediaObserver = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (!entry.isIntersecting) entry.target.pause();
      });
    }, {threshold: 0.1});
    document.querySelectorAll("#overview-video, .failure-details video").forEach(video => passiveMediaObserver.observe(video));
  }
  // Each navigation item owns the range up to the next item. Results therefore
  // includes controlled experiments, teacher analysis, and benchmark performance.
  const navItems = Array.from(navigation.querySelectorAll("a")).map(link => ({
    link, section: document.querySelector(link.getAttribute("href"))
  }));
  let navigationFrame = 0;
  const syncNavigation = () => {
    navigationFrame = 0;
    let active = navItems[0];
    navItems.forEach(item => {
      if (item.section.getBoundingClientRect().top <= 160) active = item;
    });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
      active = navItems[navItems.length - 1];
    }
    navItems.forEach(item => {
      if (item === active) item.link.setAttribute("aria-current", "location");
      else item.link.removeAttribute("aria-current");
    });
  };
  const queueNavigation = () => {
    if (!navigationFrame) navigationFrame = window.requestAnimationFrame(syncNavigation);
  };
  window.addEventListener("scroll", queueNavigation, {passive: true});
  window.addEventListener("resize", queueNavigation);
  syncNavigation();
  reducedMotion.addEventListener("change", event => {
    if (event.matches) {
      autoplay = false;
      syncAutoplay();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) document.querySelectorAll("main video").forEach(video => video.pause());
    allDemos.forEach(syncVideo);
    syncVldAutoplay();
  });
  syncAutoplay();

  const resultSets = {
    robocasa: {
      title: "RoboCasa-GR1",
      setting: "1000-demo training · 24 tasks · overall success (%)",

      rows: [["GR00T N1.6",47.6],["FLARE",55.0],["DIAL",70.2],["VLD-WAM",80.4,"DiT-B"],["VLD-WAM",82.2,"DiT-L"]]
    },
    libero: {
      title: "LIBERO",
      setting: "Spatial / Object / Goal / Long · equal-suite average success (%)",

      rows: [["π₀",94.2],["VLA-JEPA",97.2],["ImageWAM",98.4],["NowWAM",98.4],["VLD-WAM",98.4,"DiT-B"],["VLD-WAM",98.4,"DiT-L"]]
    },
    plus: {
      title: "LIBERO-Plus",
      setting: "Seven perturbation categories · overall success (%)",

      rows: [["VLA-JEPA",79.5],["ImageWAM",83.1],["π₀.₅",84.4],["NowWAM",87.7],["VLD-WAM",82.1,"DiT-B"],["VLD-WAM",85.7,"DiT-L"]]
    },
    robotwin: {
      title: "RoboTwin 2.0 · clean to randomized",
      setting: "50 clean demos / task · 50 tasks · without additional pretraining",

      rows: [["Fast-WAM",1.9],["OpenWAM",14.5],["ImageWAM",18.1],["VLD-WAM",23.9,"DiT-B"],["VLD-WAM",27.9,"DiT-L"]]
    }
  };
  resultSets.simpler = {
    title: "Simpler-Env",
    setting: "Visual matching · Google / WidowX Robot · four-task averages",

    panels: [
      {title:"Google Robot", rows:[["OpenVLA",34.3],["SpatialVLA",54.6],["π₀",51.4],["CogACT",75.2],["VideoVLA",73.1],["VLA-JEPA",65.2],["VLD-WAM",82.5,"DiT-B"],["VLD-WAM",77.1,"DiT-L"]]},
      {title:"WidowX Robot", rows:[["OpenVLA",4.2],["SpatialVLA",34.4],["π₀",53.1],["CogACT",51.3],["VideoVLA",53.1],["VLA-JEPA",57.3],["VLD-WAM",65.6,"DiT-B"],["VLD-WAM",74.0,"DiT-L"]]}
    ]
  };
  function appendResultRows(parent, rows) {
    rows.forEach(([label,value,variant]) => {
      const row=document.createElement("div");
      row.className="comparison-row"+(variant==="DiT-L"?" ours":variant?" ours-light":"");
      const name=document.createElement("span");
      name.textContent=label;
      if(variant) { const small=document.createElement("small");small.textContent=variant;name.append(" ",small); }
      const track=document.createElement("div"),fill=document.createElement("i");
      fill.style.width=value+"%";track.append(fill);
      const number=document.createElement("strong");number.textContent=value.toFixed(1);
      row.append(name,track,number);parent.append(row);
    });
  }
  function showResults(key) {
    const result=resultSets[key];
    document.querySelectorAll("[data-result]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.result===key)));
    document.getElementById("result-chart-title").textContent=result.title;
    document.getElementById("result-chart-setting").textContent=result.setting;
    const chart=document.getElementById("comparison-chart");
    chart.replaceChildren();chart.classList.toggle("comparison-paired",Boolean(result.panels));
    const panels=result.panels||[{title:result.title,rows:result.rows}];
    if(result.panels) {
      const heading=document.createElement("div");heading.className="paired-result-heading";
      ["Method",...panels.map(panel=>panel.title)].forEach(label=>{const span=document.createElement("span");span.textContent=label;heading.append(span);});
      chart.append(heading);
      panels[0].rows.forEach(([label,,variant],index)=>{
        const row=document.createElement("div");row.className="paired-result-row"+(variant==="DiT-L"?" ours":variant?" ours-light":"");
        const name=document.createElement("span");name.textContent=label;
        if(variant){const small=document.createElement("small");small.textContent=variant;name.append(" ",small);}
        row.append(name);
        panels.forEach(panel=>{
          const value=panel.rows[index][1];
          const cell=document.createElement("div");cell.className="paired-result-value";
          const track=document.createElement("div"),fill=document.createElement("i");fill.style.width=value+"%";track.append(fill);
          const number=document.createElement("strong");number.textContent=value.toFixed(1);cell.append(track,number);row.append(cell);
        });
        chart.append(row);
      });
    } else appendResultRows(chart,result.rows);
    chart.setAttribute("aria-label",panels.map(panel=>panel.title+" success rates (%): "+panel.rows.map(row=>row[0]+(row[2]?" "+row[2]:"")+" "+row[1].toFixed(1)).join(", ")).join(". "));
  }
  document.querySelectorAll("[data-result]").forEach(button=>button.addEventListener("click",()=>showResults(button.dataset.result)));
  showResults("robocasa");

  // Both panels share one encoded clock. Switching a map preserves its time;
  // choosing another domain/task restarts the demonstration. Native controls seek
  // and pause both panels together without two independent HTML media clocks.
  const vldExamples = {
    "robocasa-basket": {"domain":"robocasa","label":"Object transport","task":"Move the object from the cutting board to the basket","fps":20.0,"horizon":0.4,"replayRate":0.85},
    "robocasa-milk": {"domain":"robocasa","label":"Microwave placement","task":"Put the milk in the microwave and close it","fps":20.0,"horizon":0.4,"replayRate":0.85},
    "robocasa-drawer": {"domain":"robocasa","label":"Drawer placement","task":"Put the cup in the drawer and close it","fps":20.0,"horizon":0.4,"replayRate":0.85},
    "robocasa-cabinet": {"domain":"robocasa","label":"Cabinet placement","task":"Put the bottle in the cabinet and close it","fps":20.0,"horizon":0.4,"replayRate":0.85},
    "robocasa-plate": {"domain":"robocasa","label":"Tray-to-plate transfer","task":"Move the object from the tray to the plate","fps":20.0,"horizon":0.4,"replayRate":0.85},
    "fractal-0": {"domain":"fractal","label":"Bar retrieval","task":"Pick rxbar chocolate from bottom drawer and place on counter","fps":3,"horizon":2.667,"replayRate":1.2},
    "fractal-1": {"domain":"fractal","label":"Drawer closing","task":"Close middle drawer","fps":3,"horizon":2.667,"replayRate":1.2},
    "fractal-8": {"domain":"fractal","label":"Can retrieval","task":"Pick 7up can from bottom shelf of fridge","fps":3,"horizon":2.667,"replayRate":1.2},
    "fractal-15": {"domain":"fractal","label":"Can placement","task":"Place coke can into bottom drawer","fps":3,"horizon":2.667,"replayRate":1.2},
    "fractal-16": {"domain":"fractal","label":"Bottle positioning","task":"Place water bottle upright","fps":3,"horizon":2.667,"replayRate":1.2},
    "bridge-0": {"domain":"bridge","label":"Spoon transfer","task":"Put small spoon from basket to tray","fps":5,"horizon":1.6,"replayRate":0.9},
    "bridge-1": {"domain":"bridge","label":"Block stacking","task":"Put the blue cube on the right side of the table on top of the rectangular block","fps":5,"horizon":1.6,"replayRate":0.9},
    "bridge-2": {"domain":"bridge","label":"Object placement","task":"Put the red object into the pot","fps":5,"horizon":1.6,"replayRate":0.9},
    "bridge-5": {"domain":"bridge","label":"Broccoli removal","task":"Take broccoli out of pan","fps":5,"horizon":1.6,"replayRate":0.9},
    "bridge-8": {"domain":"bridge","label":"Drawer opening","task":"Open the drawer","fps":5,"horizon":1.6,"replayRate":0.9},
    "bowl": {"domain":"libero","label":"Bowl placement","task":"Pick up the black bowl next to the cookie box and place it on the plate","fps":20,"horizon":0.4,"replayRate":0.75},
    "drawer": {"domain":"libero","label":"Drawer opening","task":"Open the middle drawer of the cabinet","fps":20,"horizon":0.4,"replayRate":0.75},
    "mugs": {"domain":"libero","label":"Two-object placement","task":"Put the white mug on the left plate and put the yellow and white mug on the right plate","fps":20,"horizon":0.4,"replayRate":0.75},
    "libero-juice": {"domain":"libero","label":"Juice placement","task":"Pick up the orange juice and place it in the basket","fps":20,"horizon":0.4,"replayRate":0.75},
    "libero-stove": {"domain":"libero","label":"Stove control","task":"Turn on the stove","fps":20,"horizon":0.4,"replayRate":0.75},
    "robotwin-handover": {"domain":"robotwin","label":"Block handover","task":"Hand over the red block and place it on the blue pad","fps":50,"horizon":0.32,"replayRate":0.35},
    "robotwin-bottle": {"domain":"robotwin","label":"Bottle lifting","task":"Lift the green bottle with the left arm","fps":50,"horizon":0.32,"replayRate":0.35},
    "robotwin-microwave": {"domain":"robotwin","label":"Microwave opening","task":"Open the microwave by pulling its handle","fps":50,"horizon":0.32,"replayRate":0.35},
    "robotwin-bowls": {"domain":"robotwin","label":"Bowl stacking","task":"Stack the two bowls","fps":50,"horizon":0.32,"replayRate":0.35},
    "robotwin-mouse": {"domain":"robotwin","label":"Mouse placement","task":"Place the mouse on the mat","fps":50,"horizon":0.32,"replayRate":0.35}
  };
  const vldTeachers={lingbot:"LingBot-Vision",vjepa2_1:"V-JEPA 2.1",dino:"DINOv3",flux:"FLUX.2 VAE",wan:"Wan2.2 VAE"};
  let vldDomain="robocasa",vldExample="robocasa-basket",vldMap="teacher",vldTeacher="lingbot",vldRequest=0,vldDesiredTime=0;
  const taskOptions=document.getElementById("vld-task-options");
  const teacherChoice=document.getElementById("vld-teacher");
  function renderVldTasks() {
    taskOptions.replaceChildren();
    Object.entries(vldExamples).filter(([,item])=>item.domain===vldDomain).forEach(([key,item])=>{
      const button=document.createElement("button");
      button.type="button";button.dataset.vldExample=key;button.textContent=item.label;
      button.setAttribute("aria-pressed",String(key===vldExample));
      button.addEventListener("click",()=>{vldExample=key;selectVld(true,true);});
      taskOptions.append(button);
    });
  }
  function syncVldAutoplay() {
    if(!vldVisible||document.hidden||!film.paused||!autoplay) { vldFilm.pause();return; }
    if(!vldHasAutoplayed)vldFilm.play().catch(()=>{});
  }
  const vldPlayback=document.getElementById("toggle-vld");
  vldFilm.addEventListener("play",()=>{vldHasAutoplayed=true;vldPlayback.textContent="Pause";film.pause();allDemos.forEach(video=>video.pause());});
  vldFilm.addEventListener("pause",()=>{vldPlayback.textContent="Play";});
  vldPlayback.addEventListener("click",()=>{if(vldFilm.paused)vldFilm.play().catch(()=>{});else vldFilm.pause();});
  function selectVld(resetTime,startPlaying) {
    const request=++vldRequest;
    const time=resetTime?0:(vldFilm.readyState>=1?vldFilm.currentTime:vldDesiredTime);
    vldDesiredTime=time;
    vldFilm.pause();
    const item=vldExamples[vldExample];
    // Predictions belong to the saved LingBot policies, including the head-only
    // RoboTwin checkpoint. Other teacher choices display their actual targets.
    const predictionAvailable=vldTeacher==="lingbot";
    document.querySelector(".vld-map-choice").hidden=!predictionAvailable;
    if(!predictionAvailable)vldMap="teacher";
    document.getElementById("vld-task").textContent=item.task;
    document.getElementById("vld-setting").textContent=({robotwin:"Head-camera demonstration replay",fractal:"Google Robot · demonstration replay",bridge:"WidowX Robot · demonstration replay"})[item.domain]||"Demonstration replay";
    const mapLabel=vldMap==="predicted"?"VLD-WAM · predicted VLD":vldTeachers[vldTeacher]+" · VLD target";
    document.getElementById("vld-map-label").textContent=mapLabel;
    document.querySelectorAll("[data-vld-example]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.vldExample===vldExample)));
    document.querySelectorAll("[data-vld-map]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.vldMap===vldMap)));
    const mediaPath=predictionAvailable?"vld-motion/"+vldExample+"-"+vldMap:"vld-teachers/"+vldTeacher+"/"+vldExample;
    vldFilm.poster="./assets/images/"+mediaPath+".jpg";
    vldFilm.src="./assets/videos/"+mediaPath+".mp4";
    vldFilm.setAttribute("aria-label","Synchronized demonstration video and "+mapLabel);
    vldFilm.addEventListener("loadedmetadata",()=>{if(request===vldRequest)vldFilm.currentTime=Math.min(time,Math.max(0,vldFilm.duration-.05));},{once:true});
    vldFilm.load();
    if(startPlaying)vldFilm.play().catch(()=>{});
  }
  document.querySelectorAll("[data-vld-domain]").forEach(button=>button.addEventListener("click",()=>{
    vldDomain=button.dataset.vldDomain;
    vldExample=Object.keys(vldExamples).find(key=>vldExamples[key].domain===vldDomain);
    document.querySelectorAll("[data-vld-domain]").forEach(item=>item.setAttribute("aria-pressed",String(item===button)));
    renderVldTasks();selectVld(true,true);
  }));
  renderVldTasks();
  teacherChoice.addEventListener("change",()=>{
    const playing=!vldFilm.paused;
    vldTeacher=teacherChoice.value;
    vldMap="teacher";
    selectVld(false,playing);
  });
  document.querySelectorAll("[data-vld-map]").forEach(button=>button.addEventListener("click",()=>{const playing=!vldFilm.paused;vldMap=button.dataset.vldMap;selectVld(false,playing);}));
  if("IntersectionObserver" in window) {
    const observer=new IntersectionObserver(entries=>{vldVisible=entries[0].isIntersecting;syncVldAutoplay();},{threshold:.3});
    observer.observe(vldFilm);
  }

  const efficiencyToggle=document.getElementById("toggle-efficiency");
  efficiencyToggle.addEventListener("click",()=>{
    const expanded=efficiencyToggle.getAttribute("aria-expanded")==="true";
    efficiencyToggle.setAttribute("aria-expanded",String(!expanded));
    document.getElementById("efficiency-baselines").hidden=expanded;
    efficiencyToggle.textContent=expanded?"Show full comparison":"Show VLD-WAM only";
  });

  const copy = document.getElementById("copy-citation");
  const bibtex = document.getElementById("bibtex");
  const status = document.getElementById("copy-status");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtex.textContent.trim());
      copy.textContent = "Copied";
      status.textContent = "BibTeX copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Citation selected. Use your system copy command.";
    }
  });
})();
