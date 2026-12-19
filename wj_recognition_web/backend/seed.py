from database import Base, SessionLocal, engine, now
from models import Product, User
from security import hash_password

# 商城的演示商品：按六类文具各三件，图片在 frontend/public/products/ 下
SEED_PRODUCTS = [
    ('笔', '黑色中性笔', 12.9, 200, '/products/bi-zhongxing.jpg',
     '0.5mm 黑色中性笔，书写顺滑不断墨。'),
    ('笔', '书法毛笔 三支装', 39.9, 80, '/products/bi-shufa.jpg',
     '三支兼毫毛笔，笔锋饱满，适合书法练习和国画。'),
    ('笔', '钢笔 两支装', 28.0, 60, '/products/bi-gangbi.jpg',
     '金属笔身钢笔，两支装，出水顺畅。'),
    ('本子', 'A5 线圈笔记本', 19.9, 150, '/products/benzi-xianquan.jpg',
     'A5 线圈本，80 张横线内页，可平摊书写。'),
    ('本子', '皮质笔记本 两本装', 45.0, 90, '/products/benzi-pizhi.jpg',
     '两本装皮质封面笔记本，绑带设计，手感细腻。'),
    ('本子', '多色手账本', 16.5, 120, '/products/benzi-shouzhang.jpg',
     '多色内页手账本，随写随记。'),
    ('橡皮', '甜品造型橡皮 六件套', 9.9, 300, '/products/xiangpi-tiandian.jpg',
     '六款甜品造型橡皮，柔软好擦，不易碎。'),
    ('橡皮', '胡萝卜造型橡皮', 6.5, 260, '/products/xiangpi-luobo.jpg',
     '胡萝卜造型橡皮，擦得干净，趣味十足。'),
    ('橡皮', '彩色圆环橡皮', 8.8, 200, '/products/xiangpi-yuanhuan.jpg',
     '彩色圆环橡皮，多色混装，适合低年级学生。'),
    ('杯子', '企鹅情侣马克杯', 59.0, 40, '/products/beizi-qie.jpg',
     '一对企鹅造型陶瓷杯，釉面光滑，容量约 300ml。'),
    ('杯子', '便携搪瓷杯三件套', 69.0, 35, '/products/beizi-tangci.jpg',
     '搪瓷杯、壶、碟三件套，复古耐用，适合露营。'),
    ('杯子', '复古茶杯套装', 89.0, 30, '/products/beizi-chaju.jpg',
     '复古花纹茶杯茶壶套装，一壶一杯。'),
    ('尺子', '不锈钢直尺 20cm', 7.5, 400, '/products/chizi-gangchi.jpg',
     '20cm 不锈钢直尺，刻度清晰，不易折断。'),
    ('尺子', '折叠木尺 1m', 12.9, 150, '/products/chizi-zhedie.jpg',
     '1 米折叠木尺，可折叠收纳，适合木工和手工。'),
    ('尺子', '学生套尺 四件套', 15.8, 180, '/products/chizi-taochi.jpg',
     '直尺、三角尺、量角器四件套，透明材质方便读数。'),
    ('订书机', '经典红色订书机', 18.9, 120, '/products/dingshuji-hongse.jpg',
     '经典红色手持订书机，可装订约 20 张纸。'),
    ('订书机', '柠檬绿订书机', 16.9, 100, '/products/dingshuji-lv.jpg',
     '柠檬绿手持订书机，旋转底座，适合日常办公。'),
    ('订书机', '天蓝色订书机', 16.9, 100, '/products/dingshuji-lan.jpg',
     '天蓝色手持订书机，轻巧顺手。'),
]


def seed():
    """建表，确保管理员账号（admin / admin123）和商城演示商品存在"""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if db.query(User).filter(User.username == 'admin').first() is None:
            db.add(User(username='admin', password=hash_password('admin123'),
                        role='admin', is_active=1, created_at=now()))
        if db.query(Product).count() == 0:
            db.add_all([Product(category=c, name=n, price=p, stock=s, image=img,
                                description=d, sales=0, is_on=1, created_at=now())
                        for c, n, p, s, img, d in SEED_PRODUCTS])
        db.commit()
    finally:
        db.close()
