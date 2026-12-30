package com.example.orders.controller;

import static org.junit.jupiter.api.Assertions.assertSame;
import static org.mockito.Mockito.when;

import com.example.orders.model.Order;
import com.example.orders.service.OrderService;
import java.math.BigDecimal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

@ExtendWith(MockitoExtension.class)
class OrderControllerTest {

    @Mock
    private OrderService orderService;

    @InjectMocks
    private OrderController orderController;

    @Test
    void create_ShouldDelegateToService() {
        Order order = new Order(1L, "Alice Example", BigDecimal.ONE);
        when(orderService.createOrder(1L, BigDecimal.ONE)).thenReturn(order);

        assertSame(order, orderController.create(1L, BigDecimal.ONE));
    }
}
