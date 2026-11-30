let config, report, currentNets, busy=false, examUpdated=false;
const $=id=>document.getElementById(id), names={overview:'Genel bakış',plan:'Haftalık plan',exam:'Deneme güncelle',resources:'Kaynak önerileri',parent:'Veli raporu',method:'Model ve sonuçlar'};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=n=>Number(n).toLocaleString('tr-TR',{maximumFractionDigits:2});

function view(id){
  document.querySelectorAll('.view').forEach(x=>x.hidden=x.id!==id);
  document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('active',x.dataset.view===id));
  document.querySelector('.crumb').textContent='/ '+names[id];
}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>view(b.dataset.view));
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>view(b.dataset.go));
document.querySelectorAll('.print').forEach(b=>b.onclick=()=>window.print());

function inputs(){
  $('inputs').innerHTML=Object.entries(config.subjects).map(([d,n])=>`<label>${esc(n)} <span class="muted">0–${config.maximum[d]} net</span><input id="net-${d}" type="number" min="0" max="${config.maximum[d]}" step="0.01" required value="${currentNets[d]}"></label>`).join('');
}

async function analyze(updated=false){
  if(busy)return;
  busy=true;
  const old=report;
  $('status').textContent='Analiz ve dinamik plan hesaplanıyor…';
  document.querySelectorAll('select,#exam-form button').forEach(x=>x.disabled=true);
  try{
    const targetVal = $('target').value;
    let r=await fetch('/api/analyze',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        index:Number($('student').value),
        target:targetVal==='auto'?'auto':Number(targetVal),
        nets:currentNets,
        updated:updated
      })
    });
    let j=await r.json();
    if(!r.ok)throw Error(j.error||'Analiz tamamlanamadı.');
    report=j;
    render();
    if(updated){
      examUpdated=true;
      const rec=report.saat_onerisi;
      const oldHours=old?old.plan_kontrol.toplam_calisma_saati:rec.onerilen_haftalik_saat;
      const newHours=report.plan_kontrol.toplam_calisma_saati;
      const keys=new Set([...(old?Object.keys(old.ders_saatleri):[]),...Object.keys(report.ders_saatleri)]);
      const moved=old?[...keys].reduce((s,k)=>s+Math.abs((old.ders_saatleri[k]||0)-(report.ders_saatleri[k]||0)),0):0;
      $('change').hidden=false;
      $('change').innerHTML=`<b>✓ Deneme güncellendi ve çalışma düzeni yeniden oluşturuldu!</b><br>`+
        `• Toplam Net: <b>${num(report.gercek_netler.lgs_toplam_net)} / 90</b> (${esc(rec.seviye_etiketi)})<br>`+
        `• Önerilen Çalışma Süresi: <b>Haftalık ${num(rec.onerilen_haftalik_saat)} saat</b> (Günlük ortalama <b>${num(rec.onerilen_gunluk_saat)} saat</b>, ${rec.onerilen_blok} blok × 45 dk + ${num(rec.onerilen_mola_saati)} saat blok molası)<br>`+
        `• Plan Değişimi: Haftalık süre ${num(oldHours)} sa → <b>${num(newHours)} sa</b> olarak güncellendi; ders dağılımında toplam <b>${num(moved)} saatlik</b> yeniden planlama yapıldı.`;
    }
    $('status').textContent='✓ Analiz güncel · dinamik hesaplama aktif';
  }catch(e){
    $('status').textContent='Hata: '+e.message;
  }finally{
    busy=false;
    document.querySelectorAll('select,#exam-form button').forEach(x=>x.disabled=false);
  }
}

function render(){
  let a=report.yapay_zeka_analizi,c=report.plan_kontrol,w=a.zayif_oldugu_dersler,rec=report.saat_onerisi;
  const toplamNet=report.gercek_netler.lgs_toplam_net;
  const gunlukOrt=c.toplam_calisma_saati/7;

  $('orbit-hours').textContent=num(c.toplam_calisma_saati);
  $('orbit-daily').textContent=`Günlük ort. ${num(gunlukOrt)} saat · ${c.planlanan_blok} blok`;
  $('hero-recommendation').innerHTML=`Mevcut <b>${num(toplamNet)} / 90</b> toplam net ve <b>${w.length}</b> destek gereken ders için önerilen tempo: <b>haftalık ${num(rec.onerilen_haftalik_saat)} saat</b> (günlük ort. <b>${num(rec.onerilen_gunluk_saat)} saat</b>) — <i>${esc(rec.seviye_etiketi)}</i>.`;
  $('rec-hours-text').textContent=`Haftalık ${num(rec.onerilen_haftalik_saat)} sa · Günlük ort. ${num(rec.onerilen_gunluk_saat)} sa`;

  const stat=(label,value,note)=>`<article class="stat"><span>${label}</span><b>${value}</b><small>${note}</small></article>`;
  $('stats').innerHTML=
    stat('Planlanan çalışma',num(c.toplam_calisma_saati)+' sa',`Günlük ort. ${num(gunlukOrt)} sa · ${num(c.planlanan_blok*.25)} sa mola`)+
    stat('Destek önerilen ders',w.length+' / 6','Güncel net + XGBoost analizi')+
    stat('Toplam net / Tahmin',num(toplamNet)+' / '+num(a.tahmini_lgs_neti),'Gerçek net · Model tahmini')+
    stat('Plan kısıtı ihlali',c.toplam_ihlal,'Okul, uyku ve dinlenme kontrolü');

  $('subjects').innerHTML=Object.entries(config.subjects).map(([d,n])=>`<div class="subject"><b>${esc(n)}</b><div class="bar"><i style="width:${currentNets[d]/config.maximum[d]*100}%"></i></div><span>${num(currentNets[d])}/${config.maximum[d]}</span><span class="tag ${w.includes(d)?'weak':''}" title="Model destek olasılığı: %${Math.round(a.zayiflik_olasiliklari[d]*100)}">${w.includes(d)?'Pratik öneriliyor':'Pekiştirme'}</span></div>`).join('');

  $('focus-title').textContent=w.length?w.slice(0,2).map(d=>config.subjects[d]).join(' & '):'Bilgini taze tut.';
  $('focus-text').textContent=w.length?`Çalışma sürenin %${Math.round((c.zayif_konu_payi||0)*100)} kadarı destek önerilen derslere ayrıldı. Günlük ortalama ${num(gunlukOrt)} saatlik tempoyla ilerle.`:`Tüm derslerin %60 eşiğinin üzerinde! Günlük ortalama ${num(gunlukOrt)} saat dengeli tekrar öneriliyor.`;

  $('plan-summary').textContent=`${c.planlanan_blok} çalışma bloğu · Haftalık ${num(c.toplam_calisma_saati)} saat çalışma (Günlük ort. ${num(gunlukOrt)} saat) · ${num(c.planlanan_blok*.25)} saat blok molası · ${c.toplam_ihlal} kısıt ihlali`;

  $('calendar').innerHTML=Object.entries(report.haftalik_calisma_plani).sort((x,y)=>days.indexOf(x[0])-days.indexOf(y[0])).map(([day,slots])=>`<article class="day"><h3>${day}</h3>${Object.entries(slots).filter(([t,l])=>l.startsWith('Ders:')).map(([t,l])=>`<div class="block"><strong>${t}–${t.slice(0,2)}:45</strong><b>${esc(l.slice(6).split(' (')[0])}</b><small>${esc((l.split(' (')[1]||'').replace(/\)$/,'').replace(/^Zayıf - /,''))}<br>Ardından 15 dk mola</small></div>`).join('')||'<p>Serbest gün</p>'}<small>20.00–22.00 dinlenme</small></article>`).join('');

  const selected=w.length?w:a.yeterli_oldugu_dersler;
  $('resource-list').innerHTML=selected.map(d=>`<article><span class="badge">${w.includes(d)?'Temel düzey':'Pekiştirme'} · Örnek katalog</span><h2>${config.subjects[d]}</h2><p>${w.includes(d)?'Önce kavramları gözden geçir, ardından kısa alıştırmalarla dene.':'Bilgini korumak için karışık sorularla tekrar yap.'}</p><ol><li>15 dk konu özeti</li><li>20 dk ${w.includes(d)?'temel':'karma'} soru çözümü</li><li>10 dk yanlış analizi</li></ol><span class="muted">Öneri nedeni: ders neti + model destek kararı.</span></article>`).join('');

  $('parent-text').innerHTML=`<span class="badge">Demo öğrenci ${esc(report.ogrenci_id)} · ${num(toplamNet)} Net</span><h2 style="margin-top:24px">Bu haftaki hedef: ${esc(rec.seviye_etiketi)}</h2><p>Öğrencinin güncel netlerine göre bu plan toplam <b>${num(c.toplam_calisma_saati)} saat</b> (günlük ortalama <b>${num(gunlukOrt)} saat</b>) çalışmayı ${c.planlanan_blok} kısa bloğa ayırıyor. Her 45 dakikalık bloğun ardından 15 dakika mola, her akşam 20.00–22.00 arasında dinlenme zamanı korunuyor.</p><p>${w.length?`Sistem, <b>${w.map(d=>config.subjects[d]).join(', ')}</b> derslerinde ek pratik öneriyor.`:'Sistem bu değerlendirmede tüm dersleri yeterli düzeyde gördü; dengeli hız ve pekiştirme tekrarı öneriliyor.'}</p><p>“Kaç net yaptın?” sorusunun yanında “Bugün hangi konuyu daha iyi kavradın?” diye sorabilirsiniz.</p>`;
}

const days=['Pazartesi','Salı','Çarşamba','Perşembe','Cuma','Cumartesi','Pazar'];

$('exam-form').onsubmit=e=>{
  e.preventDefault();
  Object.keys(config.subjects).forEach(d=>currentNets[d]=Number($('net-'+d).value));
  analyze(true);
};

$('student').onchange=()=>{
  examUpdated=false;
  const st=config.students.find(s=>s.index===Number($('student').value));
  currentNets={...st.nets};
  report=null;
  $('change').hidden=true;
  inputs();
  analyze(false);
};

$('target').onchange=()=>analyze(examUpdated);

$('csv').onclick=()=>{
  if(!report)return;
  const rows=[['Gün','Başlangıç','Etkinlik','Çalışma (dk)','Mola (dk)']];
  days.forEach(d=>Object.entries(report.haftalik_calisma_plani[d]).forEach(([t,l])=>{if(l.startsWith('Ders:'))rows.push([d,t,l.slice(6),'45','15']);}));
  const blob=new Blob(['\ufeff'+rows.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(';')).join('\r\n')],{type:'text/csv;charset=utf-8'});
  let link=document.createElement('a');
  link.href=URL.createObjectURL(blob);
  link.download='pusula-haftalik-plan.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};

async function start(){
  try{
    const r=await fetch('/api/init');
    if(!r.ok)throw Error('Sunucuya ulaşılamadı');
    config=await r.json();
    $('student').innerHTML=config.students.map(s=>`<option value="${s.index}">Demo ${esc(s.id)} (${num(s.total_net)} net)</option>`).join('');
    currentNets={...config.students[0].nets};
    inputs();
    $('metrics').innerHTML='<h3>Sınıflandırma · destek gerektiren sınıf</h3><table><thead><tr><th>Ders</th><th>Precision</th><th>Recall</th><th>F1</th><th>Baseline F1</th><th>Eşik</th></tr></thead><tbody>'+config.classification.map(r=>`<tr><td>${config.subjects[r.ders]}</td><td>${num(r.precision)}</td><td>${num(r.recall)}</td><td>${num(r.f1)}</td><td>${num((2*r.hep_zayif_precision)/(r.hep_zayif_precision+1))}</td><td>${num(r.esik)}</td></tr>`).join('')+'</tbody></table><h3>Regresyon · toplam net</h3><table><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead><tbody>'+config.regression.map(r=>`<tr><td>${esc(r.model)}</td><td>${num(r.MAE)}</td><td>${num(r.RMSE)}</td><td>${num(r.R2)}</td></tr>`).join('')+'</tbody></table><h3>Regresör seçimi · 5-katlı CV (eğitim verisi, MAE)</h3><table><thead><tr><th>Model</th><th>CV MAE ort.</th><th>CV MAE std</th><th>Seçim</th></tr></thead><tbody>'+config.cv.map(r=>`<tr><td>${esc(r.model)}</td><td>${num(r.CV_MAE_ort)}</td><td>${num(r.CV_MAE_std)}</td><td>${r.model===config.selected_regressor?'✓ Seçildi':''}</td></tr>`).join('')+'</tbody></table>';
    await analyze(false);
  }catch(e){
    $('status').textContent='Başlatılamadı: '+e.message;
  }
}
start();
