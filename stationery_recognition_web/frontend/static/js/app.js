(function () {

  function initMotion() {
    var glow = document.getElementById('cursorGlow');
    if (glow) {
      document.addEventListener('mousemove', function (e) {
        glow.style.setProperty('--x', e.clientX + 'px');
        glow.style.setProperty('--y', e.clientY + 'px');
      });
    }

    var tw = document.getElementById('typewriter');
    if (tw) {
      var texts = (tw.getAttribute('data-texts') || '').split('|').filter(Boolean);
      if (texts.length) {
        var ti = 0, ci = 0, deleting = false;
        (function tick() {
          var t = texts[ti];
          tw.textContent = t.slice(0, ci);
          if (!deleting) {
            ci++;
            if (ci > t.length) { deleting = true; setTimeout(tick, 1500); return; }
          } else {
            ci--;
            if (ci <= 0) { deleting = false; ti = (ti + 1) % texts.length; }
          }
          setTimeout(tick, deleting ? 45 : 95);
        })();
      }
    }


    // 粒子网络背景
    var canvas = document.getElementById('bgCanvas');
    if (canvas && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      var ctx = canvas.getContext('2d');
      var dots = [];
      var initDots = function () {
        dots = [];
        var n = Math.min(80, Math.floor(window.innerWidth / 20));
        for (var i = 0; i < n; i++) {
          dots.push({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            vx: (Math.random() - 0.5) * 0.45,
            vy: (Math.random() - 0.5) * 0.45,
            r: Math.random() * 1.6 + 0.6
          });
        }
      };
      var drawDots = function () {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (var i = 0; i < dots.length; i++) {
          var d = dots[i];
          d.x += d.vx;
          d.y += d.vy;
          if (d.x < 0 || d.x > canvas.width) d.vx *= -1;
          if (d.y < 0 || d.y > canvas.height) d.vy *= -1;
          ctx.beginPath();
          ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(99, 102, 241, 0.55)';
          ctx.fill();
          for (var j = i + 1; j < dots.length; j++) {
            var e = dots[j];
            var dx = d.x - e.x, dy = d.y - e.y;
            var dist = dx * dx + dy * dy;
            if (dist < 120 * 120) {
              ctx.beginPath();
              ctx.moveTo(d.x, d.y);
              ctx.lineTo(e.x, e.y);
              ctx.strokeStyle = 'rgba(99, 102, 241, ' + (1 - Math.sqrt(dist) / 120) * 0.22 + ')';
              ctx.stroke();
            }
          }
        }
        requestAnimationFrame(drawDots);
      };
      window.addEventListener('resize', function () {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
        initDots();
      });
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
      initDots();
      drawDots();
    }

    // hero 随鼠标 3D 倾斜
    var hero = document.querySelector('.hero');
    if (hero && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      document.addEventListener('mousemove', function (e) {
        var rx = (e.clientY / window.innerHeight - 0.5) * -5;
        var ry = (e.clientX / window.innerWidth - 0.5) * 5;
        hero.style.transform = 'perspective(1200px) rotateX(' + rx + 'deg) rotateY(' + ry + 'deg)';
      });
    }

    var els = document.querySelectorAll('.card, .stat');
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) {
            en.target.classList.add('in');
            io.unobserve(en.target);
          }
        });
      }, { threshold: 0.08 });
      els.forEach(function (el) { el.classList.add('reveal'); io.observe(el); });
    } else {
      els.forEach(function (el) { el.classList.add('in'); });
    }
  }

  initMotion();
  var btnPredict = document.getElementById('btnPredict');
  if (!btnPredict) {
    return; // 非识别页，不初始化
  }

  var dropZone = document.getElementById('dropZone');
  var fileInput = document.getElementById('fileInput');
  var previewImg = document.getElementById('previewImg');
  var btnChoose = document.getElementById('btnChoose');
  var btnCamera = document.getElementById('btnCamera');
  var btnCapture = document.getElementById('btnCapture');
  var video = document.getElementById('video');
  var canvas = document.getElementById('canvas');
  var cameraTip = document.getElementById('cameraTip');
  var modeSelect = document.getElementById('modeSelect');
  var statusText = document.getElementById('statusText');
  var resultClass = document.getElementById('resultClass');
  var resultMeta = document.getElementById('resultMeta');
  var resultCard = document.getElementById('resultCard');
  var probList = document.getElementById('probList');

  var state = { file: null, dataUrl: null };
  var stream = null;

  function setStatus(text) {
    statusText.textContent = '状态：' + text;
  }

  function enablePredict(ok) {
    btnPredict.disabled = !ok;
  }

  function showPreview(src) {
    previewImg.src = src;
    previewImg.style.display = 'block';
  }

  function handleFile(file) {
    if (!file) return;
    if (!file.type || file.type.indexOf('image/') !== 0) {
      alert('请选择图片文件');
      return;
    }
    state.file = file;
    state.dataUrl = null;
    var reader = new FileReader();
    reader.onload = function (e) {
      showPreview(e.target.result);
      setStatus('已选择图片 ' + file.name);
      enablePredict(true);
    };
    reader.readAsDataURL(file);
  }

  btnChoose.addEventListener('click', function () {
    fileInput.click();
  });

  fileInput.addEventListener('change', function () {
    handleFile(fileInput.files[0]);
  });

  ['dragenter', 'dragover'].forEach(function (name) {
    dropZone.addEventListener(name, function (e) {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(function (name) {
    dropZone.addEventListener(name, function (e) {
      e.preventDefault();
      dropZone.classList.remove('dragover');
    });
  });

  dropZone.addEventListener('drop', function (e) {
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  btnCamera.addEventListener('click', function () {
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
      video.srcObject = null;
      video.style.display = 'none';
      btnCamera.textContent = '打开摄像头';
      btnCapture.disabled = true;
      cameraTip.textContent = '摄像头已关闭。';
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert('当前页面无法调用摄像头：\n' + window.location.origin +
        '\n\n浏览器只在 HTTPS 或 localhost 下开放摄像头。\n' +
        '请改用 http://127.0.0.1:5000 访问，\n' +
        '或用 python app.py --https 启动后访问 https://127.0.0.1:5443');
      return;
    }

    navigator.mediaDevices.getUserMedia({ video: true })
      .then(function (s) {
        stream = s;
        video.srcObject = s;
        video.style.display = 'block';
        btnCamera.textContent = '关闭摄像头';
        btnCapture.disabled = false;
        cameraTip.textContent = '摄像头已打开，点“拍照”截取当前画面。';
      })
      .catch(function (err) {
        alert('摄像头打开失败：' + err.message);
      });
  });

  btnCapture.addEventListener('click', function () {
    if (!stream) return;
    var width = video.videoWidth || 640;
    var height = video.videoHeight || 480;
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').drawImage(video, 0, 0, width, height);
    state.dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    state.file = null;
    showPreview(state.dataUrl);
    setStatus('已拍照');
    enablePredict(true);
  });

  function renderProbs(probs) {
    probList.innerHTML = '';
    probs.slice(0, 3).forEach(function (item) {
      var row = document.createElement('div');
      row.className = 'prob-row';
      row.innerHTML = '<span>' + item.name + '</span>' +
        '<div class="bar"><i style="width:' + item.value + '%"></i></div>' +
        '<b>' + item.value.toFixed(2) + '%</b>';
      probList.appendChild(row);
    });
  }

  btnPredict.addEventListener('click', function () {
    if (!state.file && !state.dataUrl) {
      alert('请先选择图片或拍照');
      return;
    }

    var form = new FormData();
    form.append('mode', modeSelect.value);
    if (state.file) {
      form.append('image', state.file);
    } else {
      form.append('image_data', state.dataUrl);
    }

    btnPredict.disabled = true;
    btnPredict.textContent = '识别中...';
    setStatus('正在识别...');

    fetch(window.STATIONERY.predictUrl, { method: 'POST', body: form })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (!data.ok) {
          alert(data.error || '识别失败');
          setStatus('识别失败');
          return;
        }
        resultCard.classList.remove('empty');
        resultClass.textContent = data['class'];
        resultMeta.textContent = '置信度 ' + data.confidence + '% · ' + data.mode_label;
        renderProbs(data.probs);
        setStatus('识别完成');
      })
      .catch(function (err) {
        alert('请求失败：' + err.message);
        setStatus('请求失败');
      })
      .finally(function () {
        btnPredict.disabled = false;
        btnPredict.textContent = '开始识别';
      });
  });
})();
