package com.example.orders.repository;

import com.example.orders.model.Order;
import java.util.List;

public interface OrderRepository {

    Order save(Order order);

    Order findById(Long id);

    List<Order> findAll();
}
