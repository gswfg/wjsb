from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db, now
from deps import require_user
from models import CartItem, Log, Order, OrderItem, Product
from schemas import CartIn, CartUpdate, OrderIn

router = APIRouter(prefix='/api/shop', tags=['商城'])


def product_to_dict(p, on_sale_only=True):
    """商品转成接口返回的字典；库存不足时仍然展示，但标记为不可购买"""
    if on_sale_only and not p.is_on:
        return None
    return {
        'id': p.id,
        'name': p.name,
        'category': p.category,
        'price': p.price,
        'stock': p.stock,
        'sales': p.sales,
        'image': p.image,
        'description': p.description or '',
        'is_on': bool(p.is_on),
    }


def cart_to_dict(db, user_id):
    """购物车：逐项带出商品信息，并算好数量合计与金额合计"""
    rows = (db.query(CartItem, Product)
            .outerjoin(Product, Product.id == CartItem.product_id)
            .filter(CartItem.user_id == user_id)
            .order_by(CartItem.id).all())
    items = []
    count = 0
    total = 0.0
    for item, product in rows:
        if product is None:
            continue
        subtotal = round(product.price * item.quantity, 2)
        count += item.quantity
        total += subtotal
        items.append({
            'id': item.id,
            'product_id': product.id,
            'name': product.name,
            'category': product.category,
            'price': product.price,
            'image': product.image,
            'quantity': item.quantity,
            'stock': product.stock,
            'is_on': bool(product.is_on),
            'subtotal': subtotal,
        })
    return {'items': items, 'count': count, 'total': round(total, 2)}


def order_to_dict(order, items):
    return {
        'id': order.id,
        'total': order.total,
        'status': order.status,
        'address': order.address or '',
        'created_at': order.created_at,
        'items': [
            {'product_id': row.product_id, 'name': row.name, 'price': row.price,
             'quantity': row.quantity, 'image': row.image}
            for row in items
        ],
    }


# ---------- 商品：未登录也可以浏览 ----------

@router.get('/products')
def list_products(category: str = '', q: str = '', db: Session = Depends(get_db)):
    query = db.query(Product).filter(Product.is_on == 1)
    category = (category or '').strip()
    q = (q or '').strip()
    if category:
        query = query.filter(Product.category == category)
    if q:
        query = query.filter(Product.name.like('%' + q + '%'))
    products = [product_to_dict(p) for p in query.order_by(Product.id).all()]
    categories = [c for (c,) in (db.query(Product.category)
                                .filter(Product.is_on == 1).distinct().all())]
    return {'items': products, 'categories': categories}


@router.get('/products/{product_id}')
def get_product(product_id: int, db: Session = Depends(get_db)):
    p = db.query(Product).filter(Product.id == product_id).first()
    if p is None or not p.is_on:
        raise HTTPException(status_code=404, detail='商品不存在或已下架')
    return product_to_dict(p)


# ---------- 购物车 ----------

@router.get('/cart')
def get_cart(user=Depends(require_user), db: Session = Depends(get_db)):
    return cart_to_dict(db, user.id)


@router.post('/cart')
def add_to_cart(data: CartIn, user=Depends(require_user), db: Session = Depends(get_db)):
    quantity = max(1, min(99, data.quantity))
    product = db.query(Product).filter(Product.id == data.product_id).first()
    if product is None or not product.is_on:
        raise HTTPException(status_code=404, detail='商品不存在或已下架')
    item = (db.query(CartItem)
            .filter(CartItem.user_id == user.id, CartItem.product_id == product.id)
            .first())
    current = item.quantity if item else 0
    if current + quantity > product.stock:
        raise HTTPException(status_code=400, detail=f'库存不足，最多可购买 {product.stock} 件')
    if item is None:
        item = CartItem(user_id=user.id, product_id=product.id, quantity=quantity,
                        created_at=now())
        db.add(item)
    else:
        item.quantity += quantity
    db.commit()
    return {'ok': True, 'message': '已加入购物车', 'cart': cart_to_dict(db, user.id)}


@router.put('/cart/{item_id}')
def update_cart(item_id: int, data: CartUpdate,
                user=Depends(require_user), db: Session = Depends(get_db)):
    item = (db.query(CartItem)
            .filter(CartItem.id == item_id, CartItem.user_id == user.id).first())
    if item is None:
        raise HTTPException(status_code=404, detail='购物车里没有这一项')
    if data.quantity <= 0:
        db.delete(item)
    else:
        product = db.query(Product).filter(Product.id == item.product_id).first()
        if product and data.quantity > product.stock:
            raise HTTPException(status_code=400, detail=f'库存不足，最多可购买 {product.stock} 件')
        item.quantity = min(99, data.quantity)
    db.commit()
    return {'ok': True, 'cart': cart_to_dict(db, user.id)}


@router.delete('/cart/{item_id}')
def remove_from_cart(item_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    item = (db.query(CartItem)
            .filter(CartItem.id == item_id, CartItem.user_id == user.id).first())
    if item is None:
        raise HTTPException(status_code=404, detail='购物车里没有这一项')
    db.delete(item)
    db.commit()
    return {'ok': True, 'cart': cart_to_dict(db, user.id)}


@router.delete('/cart')
def clear_cart(user=Depends(require_user), db: Session = Depends(get_db)):
    db.query(CartItem).filter(CartItem.user_id == user.id).delete()
    db.commit()
    return {'ok': True, 'cart': cart_to_dict(db, user.id)}


# ---------- 订单 ----------

@router.post('/orders')
def create_order(data: OrderIn, user=Depends(require_user), db: Session = Depends(get_db)):
    cart = cart_to_dict(db, user.id)
    if not cart['items']:
        raise HTTPException(status_code=400, detail='购物车是空的，先挑几件文具吧')
    off = [i['name'] for i in cart['items'] if not i['is_on']]
    if off:
        raise HTTPException(status_code=400, detail=f'「{off[0]}」已下架，请先从购物车移除')
    short = [i for i in cart['items'] if i['quantity'] > i['stock']]
    if short:
        raise HTTPException(status_code=400,
                            detail=f'「{short[0]["name"]}」库存不足，最多可购买 {short[0]["stock"]} 件')

    order = Order(user_id=user.id, total=cart['total'], status='待付款',
                  address=(data.address or '').strip() or None, created_at=now())
    db.add(order)
    db.flush()
    for i in cart['items']:
        db.add(OrderItem(order_id=order.id, product_id=i['product_id'], name=i['name'],
                         price=i['price'], quantity=i['quantity'], image=i['image']))
        db.query(Product).filter(Product.id == i['product_id']).update(
            {Product.stock: Product.stock - i['quantity']})
    db.query(CartItem).filter(CartItem.user_id == user.id).delete()
    db.add(Log(user_id=user.id, action='商城下单',
               detail=f'提交订单 #{order.id}，共 {cart["count"]} 件，合计 ¥{cart["total"]:.2f}',
               created_at=now()))
    db.commit()
    return {'ok': True, 'message': '订单已提交', 'order': get_order_dict(db, order)}


def get_order_dict(db, order):
    items = db.query(OrderItem).filter(OrderItem.order_id == order.id).order_by(OrderItem.id).all()
    return order_to_dict(order, items)


def _own_order(db, user, order_id):
    order = (db.query(Order).filter(Order.id == order_id, Order.user_id == user.id).first())
    if order is None:
        raise HTTPException(status_code=404, detail='订单不存在')
    return order


@router.get('/orders')
def list_orders(user=Depends(require_user), db: Session = Depends(get_db)):
    rows = (db.query(Order).filter(Order.user_id == user.id)
            .order_by(Order.id.desc()).limit(100).all())
    return [get_order_dict(db, o) for o in rows]


@router.get('/orders/{order_id}')
def get_order(order_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    return get_order_dict(db, _own_order(db, user, order_id))


@router.post('/orders/{order_id}/pay')
def pay_order(order_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    """演示用：没有接入真实支付，点击即视为付款成功"""
    order = _own_order(db, user, order_id)
    if order.status != '待付款':
        raise HTTPException(status_code=400, detail=f'订单当前是「{order.status}」，不能支付')
    order.status = '已支付'
    items = db.query(OrderItem).filter(OrderItem.order_id == order.id).all()
    for row in items:
        db.query(Product).filter(Product.id == row.product_id).update(
            {Product.sales: Product.sales + row.quantity})
    db.add(Log(user_id=user.id, action='商城支付',
               detail=f'订单 #{order.id} 支付成功，合计 ¥{order.total:.2f}', created_at=now()))
    db.commit()
    return {'ok': True, 'message': '支付成功（演示）', 'order': get_order_dict(db, order)}


@router.post('/orders/{order_id}/cancel')
def cancel_order(order_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    """取消未付款的订单，并把库存加回去"""
    order = _own_order(db, user, order_id)
    if order.status != '待付款':
        raise HTTPException(status_code=400, detail=f'订单当前是「{order.status}」，不能取消')
    order.status = '已取消'
    items = db.query(OrderItem).filter(OrderItem.order_id == order.id).all()
    for row in items:
        db.query(Product).filter(Product.id == row.product_id).update(
            {Product.stock: Product.stock + row.quantity})
    db.add(Log(user_id=user.id, action='取消订单',
               detail=f'取消订单 #{order.id}', created_at=now()))
    db.commit()
    return {'ok': True, 'message': '订单已取消', 'order': get_order_dict(db, order)}
